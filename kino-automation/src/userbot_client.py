from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from telethon import TelegramClient
from telethon.errors import BotResponseTimeoutError, ChannelPrivateError, ChatWriteForbiddenError
from telethon.sessions import StringSession
from telethon.tl.custom.message import Message
from telethon.tl.types import ReplyInlineMarkup, ReplyKeyboardHide, ReplyKeyboardMarkup

from src.db import Database, UserbotAccountRecord

logger = logging.getLogger(__name__)

# Asilmedia boti «Biroz sekinroq. Bir daqiqadan so'ng urinib ko'ring» desa
RATE_LIMIT_WAIT_SEC = 65
RATE_LIMIT_RETRIES = 3


class AsilmediaBotError(RuntimeError):
    """Raised when Asilmedia bot cannot provide the requested movie."""


class AsilmediaRateLimitError(AsilmediaBotError):
    """Raised when Asilmedia bot asks to slow down ("Biroz sekinroq...")."""


class AsilmediaDailyLimitError(AsilmediaBotError):
    """Raised when Asilmedia bot's daily limit is reached on an account."""

    def __init__(self, message: str, retry_after_seconds: int = 43200) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class AsilmediaItemNotFoundError(AsilmediaBotError):
    """Raised when a requested season or episode does not exist in Asilmedia bot."""


class PublicBotUploadError(RuntimeError):
    """Raised when uploading a movie to the target public bot fails."""


@dataclass
class PickedButton:
    row: int
    col: int
    text: str
    category: str  # "season" | "episode" | "quality" | "pagination" | "action" | "fallback"


_SKIP_KEYWORDS = (
    "obuna",
    "a'zo",
    "azo",
    "kanal",
    "orqaga",
    "bekor",
    "share",
    "ulashish",
    "do'stga",
    "dostga",
    "fasllar",
    "qismlar",
    "yangi qism",
    "xabar ber",
    "saytda",
    "sevimlilar",
    "yordam",
    "⬅",
    "◀",
    "❌",
    "bosh sahifa",
    "asosiy menyu",
)

_DAILY_LIMIT_KEYWORDS = (
    "kunlik chegaraga yetdingiz",
    "kunlik chegara",
    "kuniga shuncha",
    "keyin ochiladi",
    "xil kino/serial oldingiz",
    "kunlik limit",
    "limit tugadi",
    "ertaga qayta",
    "cheklov tugagach",
)

_HOURS_RE = re.compile(r"(\d+)\s*soat", re.IGNORECASE)
_MINS_RE = re.compile(r"(\d+)\s*daqiqa", re.IGNORECASE)

_SEASON_ANY_RE = re.compile(
    r"\b(\d+)\s*[-]?\s*(?:fasl|mavsum|sezon|season)\b|(?:fasl|mavsum|sezon|season)\s*[-]?\s*(\d+)\b"
)
_EPISODE_ANY_RE = re.compile(
    r"\b(\d+)\s*[-]?\s*(?:qism|seriya|epizod|episode|part|ep)\b|(?:qism|seriya|epizod|episode|part|ep)\s*[-]?\s*(\d+)\b"
)
_RANGE_RE = re.compile(r"\b(\d+)\s*[-–]\s*(\d+)\b")
_QUALITY_ANY_RE = re.compile(
    r"\b(2160|1440|1080|720|480|360|240)\s*p?\b|\b(full\s*hd|hd|sd|mobile|mp4|mkv)\b"
)
_NEXT_PAGE_RE = re.compile(r"(?:keyingi(?!\s*qism)|oldinga|next|➡|▶|⏭|>>|→)")
_NEXT_EPISODE_RE = re.compile(r"keyingi\s*qism", re.IGNORECASE)
_APOS_RE = re.compile(r"[ʻʼ‘’`´]")
_TOTAL_COUNT_RE = re.compile(r"jami:?\s*(\d+)", re.IGNORECASE)


def is_asilmedia_limit_message(text: str) -> bool:
    low = text.lower()
    return any(kw in low for kw in _DAILY_LIMIT_KEYWORDS)


def is_asilmedia_rate_limit_message(text: str) -> bool:
    """«⏳ Biroz sekinroq. Bir daqiqadan so'ng urinib ko'ring.» kabi vaqtinchalik cheklov."""
    low = _APOS_RE.sub("'", text.lower())
    return "sekinroq" in low or ("daqiqadan so" in low and "urinib" in low)


def parse_asilmedia_limit_wait_seconds(text: str, default_seconds: int = 12 * 3600) -> int:
    """Parse wait duration like '1 soat 6 daqiqadan keyin ochiladi' into seconds."""
    h_match = _HOURS_RE.search(text)
    m_match = _MINS_RE.search(text)
    hours = int(h_match.group(1)) if h_match else 0
    mins = int(m_match.group(1)) if m_match else 0
    total = hours * 3600 + mins * 60
    return total if total > 0 else default_seconds


def _is_video_message(msg: Message) -> bool:
    if msg.video is not None:
        return True
    if msg.document is not None:
        mime = getattr(msg.document, "mime_type", "") or ""
        if mime.startswith("video/"):
            return True
    return False


def _match_number_in_pattern(pattern: re.Pattern[str], text: str) -> int | None:
    match = pattern.search(text.lower())
    if not match:
        return None
    for group in match.groups():
        if group and group.isdigit():
            return int(group)
    return None


def _standalone_number(text: str) -> int | None:
    cleaned = re.sub(r"[^\w\s-]", "", text).strip()
    if cleaned.isdigit():
        return int(cleaned)
    return None


def _looks_like_episode_menu(candidates: list[tuple[int, int, str]], message_text: str) -> bool:
    if any(_EPISODE_ANY_RE.search(text.lower()) for _, _, text in candidates):
        return True
    low_msg = message_text.lower()
    if any(word in low_msg for word in ("qism", "seriya", "epizod", "episode")) and any(
        _standalone_number(text) is not None for _, _, text in candidates
    ):
        return True
    numeric_count = sum(1 for _, _, text in candidates if _standalone_number(text) is not None)
    return numeric_count >= 2


def _find_next_button(candidates: list[tuple[int, int, str]]) -> PickedButton | None:
    for r, c, t in candidates:
        if _NEXT_PAGE_RE.search(t.lower()):
            return PickedButton(r, c, t, "pagination")
    return None


def _find_next_episode_button(buttons: list[list[Any]] | None) -> tuple[int, int, str] | None:
    if not buttons:
        return None
    for r_idx, row in enumerate(buttons):
        for c_idx, btn in enumerate(row):
            if getattr(btn, "url", None):
                continue
            text = (getattr(btn, "text", "") or "").strip()
            if _NEXT_EPISODE_RE.search(text):
                return r_idx, c_idx, text
    return None


def pick_navigation_button(
    buttons: list[list[Any]],
    *,
    preferred_quality: str = "720p",
    target_season: int = 1,
    target_episode: int = 1,
    message_text: str = "",
    strict_match: bool = False,
) -> PickedButton | None:
    """
    Classify inline keyboard buttons from Asilmedia's bot and select the right button
    across Season (fasl), Episode (qism), Quality (sifat), or Pagination menus.
    """
    candidates: list[tuple[int, int, str]] = []
    for r_idx, row in enumerate(buttons):
        for c_idx, btn in enumerate(row):
            if getattr(btn, "url", None):
                continue
            text = (getattr(btn, "text", "") or "").strip()
            if not text:
                continue
            low = text.lower()
            if any(word in low for word in _SKIP_KEYWORDS):
                continue
            candidates.append((r_idx, c_idx, text))

    if not candidates:
        return None

    # 1. Quality menu check
    quality_buttons = [
        (r, c, t)
        for r, c, t in candidates
        if _QUALITY_ANY_RE.search(t.lower())
        and not _SEASON_ANY_RE.search(t.lower())
        and not _EPISODE_ANY_RE.search(t.lower())
    ]
    if quality_buttons:
        pref_digits = re.sub(r"\D", "", preferred_quality) or "720"
        quality_patterns = [
            rf"\b{re.escape(preferred_quality.lower())}\b",
            rf"\b{re.escape(pref_digits)}\s*p?\b",
            r"\b720\s*p?\b",
            r"\b1080\s*p?\b",
            r"\b480\s*p?\b",
            r"\b360\s*p?\b",
            r"\bfull\s*hd\b|\bhd\b",
            r"\bmp4\b",
        ]
        for pattern in quality_patterns:
            for r, c, t in quality_buttons:
                if re.search(pattern, t.lower()):
                    return PickedButton(r, c, t, "quality")
        r, c, t = quality_buttons[0]
        return PickedButton(r, c, t, "quality")

    # 2. Season (fasl/mavsum) menu check
    season_buttons = [
        (r, c, t, _match_number_in_pattern(_SEASON_ANY_RE, t))
        for r, c, t in candidates
        if _SEASON_ANY_RE.search(t.lower())
    ]
    if season_buttons:
        for r, c, t, num in season_buttons:
            if num == target_season:
                return PickedButton(r, c, t, "season")
        next_btn = _find_next_button(candidates)
        if next_btn and all(num is not None and num < target_season for _, _, _, num in season_buttons):
            return next_btn
        if strict_match:
            return None
        r, c, t, _ = season_buttons[0]
        return PickedButton(r, c, t, "season")

    # 3. Episode (qism/seriya/part) menu check
    if _looks_like_episode_menu(candidates, message_text):
        ep_candidates: list[tuple[int, int, str, int | None]] = []
        for r, c, t in candidates:
            if _NEXT_PAGE_RE.search(t.lower()):
                continue
            ep_num = _match_number_in_pattern(_EPISODE_ANY_RE, t)
            if ep_num is None:
                ep_num = _standalone_number(t)
            ep_candidates.append((r, c, t, ep_num))

        for r, c, t, num in ep_candidates:
            if num == target_episode:
                return PickedButton(r, c, t, "episode")

        for r, c, t, _ in ep_candidates:
            range_match = _RANGE_RE.search(t)
            if range_match:
                start_n, end_n = int(range_match.group(1)), int(range_match.group(2))
                if start_n <= target_episode <= end_n:
                    return PickedButton(r, c, t, "episode")

        nums_on_page = [num for _, _, _, num in ep_candidates if num is not None]
        if nums_on_page and target_episode > max(nums_on_page):
            next_btn = _find_next_button(candidates)
            if next_btn:
                return next_btn

        if strict_match:
            return None
        if ep_candidates:
            r, c, t, _ = ep_candidates[0]
            return PickedButton(r, c, t, "episode")

    # 4. Action/download button check
    for r, c, t in candidates:
        if re.search(r"yuklash|yuklab|ko'rish|download|скачать", t.lower()):
            return PickedButton(r, c, t, "action")

    # 5. Fallback
    r, c, t = candidates[0]
    return PickedButton(r, c, t, "fallback")


def _pick_best_button(
    buttons: list[list[Any]],
    preferred_quality: str = "720p",
    target_season: int = 1,
    target_episode: int = 1,
    message_text: str = "",
) -> tuple[int, int, str] | None:
    """Backward-compatible helper returning (row, col, text) for button selection."""
    picked = pick_navigation_button(
        buttons,
        preferred_quality=preferred_quality,
        target_season=target_season,
        target_episode=target_episode,
        message_text=message_text,
    )
    if picked is None:
        return None
    return picked.row, picked.col, picked.text


async def _wait_next_bot_event(conv: Any, timeout: float = 35.0) -> Message:
    """Wait for either a new message or an edited message in a Telethon conversation."""
    resp_fut = asyncio.ensure_future(conv.get_response(timeout=timeout))
    edit_fut = asyncio.ensure_future(conv.get_edit(timeout=timeout))
    done, pending = await asyncio.wait(
        {resp_fut, edit_fut},
        return_when=asyncio.FIRST_COMPLETED,
    )
    for fut in pending:
        fut.cancel()
        try:
            await fut
        except BaseException:
            pass
    finished = next(iter(done))
    return finished.result()


def _norm_text(text: str | None) -> str:
    """Kichik harf + barcha apostrof turlari bir xil (g'azab, g‘azab, gʻazab ...)."""
    return _APOS_RE.sub("'", (text or "").lower())


def _find_button_pos(msg: Message | None, keyword: str) -> tuple[int, int] | None:
    """Xabar tugmalari ichidan matni `keyword` ni o'z ichiga olganini topadi (havolali tugmalarsiz)."""
    if msg is None or not msg.buttons:
        return None
    kw = _norm_text(keyword)
    for r_idx, row in enumerate(msg.buttons):
        for c_idx, btn in enumerate(row):
            if getattr(btn, "url", None):
                continue
            if kw in _norm_text(getattr(btn, "text", "")):
                return r_idx, c_idx
    return None


@dataclass
class BotButton:
    text: str
    inline: bool


@dataclass
class BotMessage:
    id: int
    text: str
    buttons: list[list[BotButton]]  # faqat shu xabarga biriktirilgan (inline) tugmalar


@dataclass
class BotScreen:
    messages: list[BotMessage]  # botning oxirgi xabarlari, eskisidan yangisiga
    reply_keyboard: list[str]  # ekran pastidagi doimiy (reply) tugmalar

    def as_text(self) -> str:
        parts: list[str] = []
        for m in self.messages:
            line = f"[xabar #{m.id}] {m.text.strip()[:600] or '(matnsiz)'}"
            btns = [b.text for row in m.buttons for b in row]
            if btns:
                line += "\n   inline tugmalar: " + " | ".join(btns)
            parts.append(line)
        if self.reply_keyboard:
            parts.append("Pastdagi doimiy tugmalar: " + " | ".join(self.reply_keyboard))
        return "\n".join(parts) or "(bot hali javob bermadi)"


class PublicBotSession:
    """
    Public bot bilan past darajadagi ishlash: matn yuborish, tugma bosish, video yuborish va
    botning oxirgi xabarlarini o'qish. Gemini agenti (upload_agent.py) shu orqali botni boshqaradi.
    Foydalanish: `async with userbot.public_bot_session(...) as session:`
    """

    def __init__(
        self,
        service: UserbotService,
        bot_username: str,
        *,
        storage_chat_id: int | None = None,
        storage_message_ids: list[int] | None = None,
        captions: list[str] | None = None,
        settle_timeout: float = 14.0,
    ) -> None:
        self._service = service
        self.bot_username = bot_username
        self._storage_chat_id = storage_chat_id
        self._storage_message_ids = storage_message_ids or []
        self._captions = captions or []
        self._settle_timeout = settle_timeout
        self._medias: list[Any] = []
        self.videos_sent = 0

    @property
    def videos_total(self) -> int:
        return len(self._storage_message_ids)

    @property
    def _client(self) -> TelegramClient:
        return self._service.client

    async def __aenter__(self) -> PublicBotSession:
        await self._service._ensure_connected()
        await self._service._bot_lock.acquire()
        try:
            if self._storage_message_ids:
                stored = await self._client.get_messages(self._storage_chat_id, ids=self._storage_message_ids)
                for mid, stored_msg in zip(self._storage_message_ids, stored):
                    if stored_msg is None or not stored_msg.media:
                        raise PublicBotUploadError(f"Storage message {mid} in {self._storage_chat_id} has no media")
                    self._medias.append(stored_msg.media)
            await self.send_text("/start")
        except BaseException:
            self._service._bot_lock.release()
            raise
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        self._service._bot_lock.release()

    async def _incoming(self, limit: int = 12) -> list[Message]:
        msgs = await self._client.get_messages(self.bot_username, limit=limit)
        return [m for m in msgs if not m.out]  # eng yangisidan boshlab

    async def screen(self, n: int = 3) -> BotScreen:
        incoming = await self._incoming()
        recent: list[BotMessage] = []
        for m in reversed(incoming[:n]):
            rows: list[list[BotButton]] = []
            if isinstance(m.reply_markup, ReplyInlineMarkup) and m.buttons:
                for row in m.buttons:
                    rows.append([BotButton(text=(getattr(b, "text", "") or ""), inline=True) for b in row])
            recent.append(BotMessage(id=m.id, text=m.raw_text or "", buttons=rows))
        reply_keyboard: list[str] = []
        for m in incoming:
            markup = m.reply_markup
            if isinstance(markup, ReplyKeyboardMarkup):
                reply_keyboard = [b.text for row in markup.rows for b in row.buttons]
                break
            if isinstance(markup, ReplyKeyboardHide):
                break
        return BotScreen(messages=recent, reply_keyboard=reply_keyboard)

    async def _fingerprint(self) -> tuple[Any, ...]:
        incoming = await self._incoming(6)
        return tuple(
            (
                m.id,
                m.raw_text,
                tuple(getattr(b, "text", "") for row in (m.buttons or []) for b in row),
            )
            for m in incoming[:3]
        )

    async def _settle(self, before: tuple[Any, ...], timeout: float | None = None) -> None:
        """Bot javob berguncha (yangi xabar yoki tahrir) kutadi."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + (timeout or self._settle_timeout)
        while loop.time() < deadline:
            await asyncio.sleep(1.2)
            if await self._fingerprint() != before:
                await asyncio.sleep(1.5)  # ketma-ket kelayotgan xabarlarni ham kutamiz
                return

    async def send_text(self, text: str) -> None:
        before = await self._fingerprint()
        await self._client.send_message(self.bot_username, text)
        await self._settle(before)

    async def click(self, label: str) -> bool:
        target = _norm_text(label).strip()
        if not target:
            return False
        incoming = await self._incoming()
        before = await self._fingerprint()

        # 1) inline tugmalar (avval aniq mos, keyin "ichida bor")
        for exact in (True, False):
            for m in incoming[:4]:
                if not (isinstance(m.reply_markup, ReplyInlineMarkup) and m.buttons):
                    continue
                for r_idx, row in enumerate(m.buttons):
                    for c_idx, btn in enumerate(row):
                        if getattr(btn, "url", None):
                            continue
                        btn_text = _norm_text(getattr(btn, "text", "")).strip()
                        if (btn_text == target) if exact else (target in btn_text):
                            try:
                                await m.click(r_idx, c_idx)
                            except (BotResponseTimeoutError, asyncio.TimeoutError):
                                logger.info("Tugma bosildi, lekin bot callback'ga javob bermadi: %r", btn_text)
                            await self._settle(before)
                            return True

        # 2) pastdagi doimiy (reply) tugmalar: tugma matnini yuboramiz
        screen = await self.screen(1)
        for exact in (True, False):
            for text in screen.reply_keyboard:
                t = _norm_text(text).strip()
                if (t == target) if exact else (target in t):
                    await self._client.send_message(self.bot_username, text)
                    await self._settle(before)
                    return True
        return False

    async def send_video(self) -> bool:
        if self.videos_sent >= len(self._medias):
            return False
        before = await self._fingerprint()
        idx = self.videos_sent
        caption = self._captions[idx] if idx < len(self._captions) and self._captions[idx] else ""
        await self._client.send_file(self.bot_username, self._medias[idx], caption=caption[:1024])
        self.videos_sent += 1
        await self._settle(before, timeout=max(self._settle_timeout, 20.0))
        return True


class UserbotService:
    """Telethon userbot for downloading clips and fetching movies/series from Asilmedia's bot."""

    def __init__(
        self,
        session_name: str,
        api_id: int,
        api_hash: str,
        string_session: str | None = None,
        label: str = "primary",
    ) -> None:
        session: str | StringSession = (
            StringSession(string_session.strip())
            if string_session and string_session.strip()
            else session_name
        )
        self.client = TelegramClient(session, api_id, api_hash)
        self.label = label
        self.user_id: int | None = None
        self.username: str | None = None
        self._bot_lock = asyncio.Lock()

    async def start(self) -> None:
        await self.client.start()
        me = await self.client.get_me()
        self.user_id = me.id
        self.username = getattr(me, "username", None)
        self.label = f"@{self.username}" if self.username else (getattr(me, "first_name", None) or self.label)
        logger.info("Userbot started as %s (id=%s)", self.label, me.id)

    async def stop(self) -> None:
        await self.client.disconnect()

    async def _ensure_connected(self) -> None:
        if not self.client.is_connected():
            logger.warning("Userbot %s disconnected; reconnecting...", self.label)
            await self.client.connect()

    async def download_group_video(
        self,
        chat_id: int,
        message_id: int,
        dest_path: Path,
    ) -> Path:
        """Download video from a group message via MTProto (no 20MB Bot API limit)."""
        await self._ensure_connected()
        msg = await self.client.get_messages(chat_id, ids=message_id)
        if msg is None or not msg.media:
            raise FileNotFoundError(f"Message {message_id} in chat {chat_id} has no media")
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        saved = await self.client.download_media(msg, file=str(dest_path))
        if not saved:
            raise RuntimeError("Telethon download_media returned empty path")
        return Path(saved)

    async def _send_video_to_storage_with_relay(
        self,
        *,
        media: Any,
        storage_chat_id: int,
        storage_caption: str,
        relay_service: UserbotService | None = None,
    ) -> int:
        """Send media directly to storage_chat_id, or relay via primary account if access is missing."""
        try:
            sent = await self.client.send_message(
                storage_chat_id,
                message=storage_caption,
                file=media,
            )
            return sent.id
        except (ChatWriteForbiddenError, ChannelPrivateError, ValueError) as exc:
            if relay_service is None or relay_service is self:
                raise
            target_peer: Any = relay_service.username or relay_service.user_id
            if target_peer is None:
                raise RuntimeError("Primary userbot has no peer ID for media relay") from exc
            logger.info(
                "Relaying media from %s to storage via primary userbot %s (%s)",
                self.label,
                relay_service.label,
                exc,
            )
            await relay_service._ensure_connected()
            async with relay_service.client.conversation(target_peer, timeout=45) as relay_conv:
                await self.client.send_message(target_peer, message=storage_caption, file=media)
                relayed_msg = await relay_conv.get_response(timeout=30)
                copied = await relay_service.client.send_message(
                    storage_chat_id,
                    message=storage_caption,
                    file=relayed_msg.media,
                )
                return copied.id

    async def _step_until_video(
        self,
        *,
        conv: Any,
        initial_msg: Message,
        bot_username: str,
        storage_chat_id: int,
        preferred_quality: str,
        target_season: int,
        target_episode: int,
        storage_caption: str,
        max_steps: int = 12,
        strict_match: bool = False,
        seen_media_ids: set[int] | None = None,
        relay_service: UserbotService | None = None,
    ) -> tuple[int, Message]:
        msg = initial_msg
        used_season_menu = False
        used_episode_menu = False

        for _ in range(max_steps):
            if _is_video_message(msg):
                media_obj = msg.video or msg.document
                media_id = getattr(media_obj, "id", None)
                if seen_media_ids is not None and media_id is not None:
                    if media_id in seen_media_ids:
                        raise AsilmediaItemNotFoundError("Duplicate media returned (end of episodes)")
                    seen_media_ids.add(media_id)
                sent_id = await self._send_video_to_storage_with_relay(
                    media=msg.media,
                    storage_chat_id=storage_chat_id,
                    storage_caption=storage_caption,
                    relay_service=relay_service,
                )
                return sent_id, msg

            msg_text = msg.raw_text or ""
            text_low = msg_text.lower()
            if is_asilmedia_limit_message(msg_text):
                wait_sec = parse_asilmedia_limit_wait_seconds(msg_text)
                raise AsilmediaDailyLimitError(msg_text[:280], retry_after_seconds=wait_sec)
            if is_asilmedia_rate_limit_message(msg_text):
                raise AsilmediaRateLimitError(
                    f"@{bot_username} cheklov qo'ydi (biroz sekinroq). Oxirgi javob: {msg_text[:200]}"
                )

            picked = (
                pick_navigation_button(
                    msg.buttons,
                    preferred_quality=preferred_quality,
                    target_season=target_season,
                    target_episode=target_episode,
                    message_text=msg_text,
                    strict_match=strict_match,
                )
                if msg.buttons
                else None
            )

            if any(w in text_low for w in ("obuna", "a'zo bo'ling", "subscribe")) and picked is None:
                raise AsilmediaBotError(
                    f"@{bot_username} majburiy obuna so'ramoqda: {msg_text[:200]}"
                )

            if msg.buttons:
                if picked is None:
                    if strict_match:
                        raise AsilmediaItemNotFoundError(
                            f"{target_season}-fasl {target_episode}-qism topilmadi"
                        )
                    raise AsilmediaBotError(
                        f"@{bot_username} dan mos tugma topilmadi: {msg_text[:200]}"
                    )
                if picked.category == "season":
                    used_season_menu = True
                elif picked.category == "episode":
                    used_episode_menu = True
                logger.info(
                    "Clicking @%s [%s] (%s) button %r",
                    bot_username,
                    self.label,
                    picked.category,
                    picked.text,
                )
                await msg.click(picked.row, picked.col)
                msg = await _wait_next_bot_event(conv, timeout=40)
                continue

            try:
                msg = await conv.get_response(timeout=20)
            except asyncio.TimeoutError:
                break

        if strict_match and (
            (target_season > 1 and not used_season_menu)
            or (target_episode > 1 and not used_episode_menu)
        ):
            raise AsilmediaItemNotFoundError(f"{target_season}-fasl {target_episode}-qism mavjud emas")

        raise AsilmediaBotError(
            f"@{bot_username} video fayl yubormadi. Oxirgi javob: {(msg.raw_text or '')[:200]}"
        )

    async def _fetch_single_video_once(
        self,
        *,
        bot_username: str,
        storage_chat_id: int,
        start_payload: str | None,
        fallback_query: str | None,
        preferred_quality: str,
        target_season: int,
        target_episode: int,
        storage_caption: str,
        max_steps: int = 12,
        strict_match: bool = False,
        seen_media_ids: set[int] | None = None,
        relay_service: UserbotService | None = None,
    ) -> int:
        async with self.client.conversation(bot_username, timeout=45) as conv:
            if start_payload:
                await conv.send_message(f"/start {start_payload}")
            else:
                await conv.send_message(str(fallback_query))
            msg = await conv.get_response(timeout=30)
            sent_id, _ = await self._step_until_video(
                conv=conv,
                initial_msg=msg,
                bot_username=bot_username,
                storage_chat_id=storage_chat_id,
                preferred_quality=preferred_quality,
                target_season=target_season,
                target_episode=target_episode,
                storage_caption=storage_caption,
                max_steps=max_steps,
                strict_match=strict_match,
                seen_media_ids=seen_media_ids,
                relay_service=relay_service,
            )
            return sent_id

    async def _fetch_single_video_unlocked(self, **kwargs: Any) -> int:
        """Bitta videoni oladi; Asilmedia «sekinroq» desa, kutib qayta urinadi."""
        for attempt in range(1, RATE_LIMIT_RETRIES + 1):
            try:
                return await self._fetch_single_video_once(**kwargs)
            except AsilmediaRateLimitError as exc:
                if attempt >= RATE_LIMIT_RETRIES:
                    raise
                logger.warning(
                    "Asilmedia boti cheklov qo'ydi (%s, urinish %d/%d); %d soniya kutiladi",
                    self.label,
                    attempt,
                    RATE_LIMIT_RETRIES,
                    RATE_LIMIT_WAIT_SEC,
                )
                await asyncio.sleep(RATE_LIMIT_WAIT_SEC)
        raise AsilmediaRateLimitError("Asilmedia boti cheklov qo'ydi")  # pragma: no cover

    async def fetch_movie_to_storage(
        self,
        *,
        bot_username: str,
        storage_chat_id: int,
        start_payload: str | None = None,
        fallback_query: str | None = None,
        preferred_quality: str = "720p",
        target_season: int = 1,
        target_episode: int = 1,
        storage_caption: str = "",
        max_steps: int = 12,
        relay_service: UserbotService | None = None,
    ) -> int:
        """Navigate Asilmedia bot's menus and save the video into storage_chat_id."""
        if not start_payload and not fallback_query:
            raise ValueError("Either start_payload or fallback_query must be provided")

        await self._ensure_connected()
        async with self._bot_lock:
            return await self._fetch_single_video_unlocked(
                bot_username=bot_username,
                storage_chat_id=storage_chat_id,
                start_payload=start_payload,
                fallback_query=fallback_query,
                preferred_quality=preferred_quality,
                target_season=target_season,
                target_episode=target_episode,
                storage_caption=storage_caption,
                max_steps=max_steps,
                relay_service=relay_service,
            )

    async def fetch_episode_range_to_storage(
        self,
        *,
        bot_username: str,
        storage_chat_id: int,
        start_payload: str | None = None,
        fallback_query: str | None = None,
        preferred_quality: str = "720p",
        target_season: int = 1,
        episode_start: int = 1,
        episode_end: int = 1,
        base_title: str = "",
        relay_service: UserbotService | None = None,
    ) -> list[tuple[int, int]]:
        """Fetch a range of episodes for a given season into storage_chat_id."""
        if not start_payload and not fallback_query:
            raise ValueError("Either start_payload or fallback_query must be provided")

        await self._ensure_connected()
        saved: list[tuple[int, int]] = []
        async with self._bot_lock:
            for ep in range(episode_start, episode_end + 1):
                caption = f"🎬 {base_title}\n📺 {target_season}-fasl, {ep}-qism ({preferred_quality})"
                try:
                    msg_id = await self._fetch_single_video_unlocked(
                        bot_username=bot_username,
                        storage_chat_id=storage_chat_id,
                        start_payload=start_payload,
                        fallback_query=fallback_query,
                        preferred_quality=preferred_quality,
                        target_season=target_season,
                        target_episode=ep,
                        storage_caption=caption,
                        relay_service=relay_service,
                    )
                    saved.append((ep, msg_id))
                except AsilmediaDailyLimitError:
                    raise
                except Exception as exc:
                    if saved:
                        logger.warning(
                            "Stopped batch episode fetch at %s-fasl %s-qism: %s",
                            target_season,
                            ep,
                            exc,
                        )
                        break
                    raise
        return saved

    async def fetch_all_series_to_storage(
        self,
        *,
        bot_username: str,
        storage_chat_id: int,
        start_payload: str | None = None,
        fallback_query: str | None = None,
        preferred_quality: str = "720p",
        base_title: str = "",
        max_episodes: int = 30,
        max_seasons: int = 12,
        start_season: int = 1,
        start_episode: int = 1,
        seen_media_ids: set[int] | None = None,
        progress_callback: Any | None = None,
        relay_service: UserbotService | None = None,
    ) -> tuple[list[tuple[int, int, int]], str | None]:
        """
        Walk through seasons/episodes using fast '⏩ Keyingi qism' chaining when available,
        falling back to /start navigation on season transitions.
        Asilmedia «Biroz sekinroq» desa, kutib shu qismni qayta urinadi.
        """
        if not start_payload and not fallback_query:
            raise ValueError("Either start_payload or fallback_query must be provided")

        await self._ensure_connected()
        saved: list[tuple[int, int, int]] = []
        media_ids = seen_media_ids if seen_media_ids is not None else set()
        stop_reason: str | None = None

        active_conv: Any = None
        last_video_msg: Message | None = None

        async def _close_conv() -> None:
            nonlocal active_conv
            if active_conv is not None:
                try:
                    await active_conv.__aexit__(None, None, None)
                except Exception:
                    pass
                active_conv = None

        async def _fetch_episode(season: int, ep: int) -> tuple[int, Message]:
            nonlocal active_conv
            caption = f"🎬 {base_title}\n📺 {season}-fasl, {ep}-qism ({preferred_quality})"
            next_ep_btn = (
                _find_next_episode_button(last_video_msg.buttons)
                if last_video_msg is not None and active_conv is not None
                else None
            )
            if next_ep_btn is not None and last_video_msg is not None:
                r_idx, c_idx, btn_label = next_ep_btn
                logger.info("Fast-chaining @%s via %r", bot_username, btn_label)
                await last_video_msg.click(r_idx, c_idx)
                next_msg = await _wait_next_bot_event(active_conv, timeout=40)
                return await self._step_until_video(
                    conv=active_conv,
                    initial_msg=next_msg,
                    bot_username=bot_username,
                    storage_chat_id=storage_chat_id,
                    preferred_quality=preferred_quality,
                    target_season=season,
                    target_episode=ep,
                    storage_caption=caption,
                    strict_match=True,
                    seen_media_ids=media_ids,
                    relay_service=relay_service,
                )

            await _close_conv()
            active_conv = self.client.conversation(bot_username, timeout=45)
            await active_conv.__aenter__()
            if start_payload:
                await active_conv.send_message(f"/start {start_payload}")
            else:
                await active_conv.send_message(str(fallback_query))
            first_msg = await active_conv.get_response(timeout=30)
            return await self._step_until_video(
                conv=active_conv,
                initial_msg=first_msg,
                bot_username=bot_username,
                storage_chat_id=storage_chat_id,
                preferred_quality=preferred_quality,
                target_season=season,
                target_episode=ep,
                storage_caption=caption,
                strict_match=(season > 1 or ep > 1),
                seen_media_ids=media_ids,
                relay_service=relay_service,
            )

        async with self._bot_lock:
            for season in range(start_season, max_seasons + 1):
                if len(saved) >= max_episodes:
                    break

                ep_begin = start_episode if season == start_season else 1
                season_count = 0
                last_video_msg = None

                try:
                    for ep in range(ep_begin, 200):
                        if len(saved) >= max_episodes:
                            break

                        try:
                            attempt = 0
                            while True:
                                try:
                                    msg_id, video_msg = await _fetch_episode(season, ep)
                                    break
                                except AsilmediaRateLimitError:
                                    attempt += 1
                                    if attempt >= RATE_LIMIT_RETRIES:
                                        raise
                                    logger.warning(
                                        "Asilmedia boti cheklov qo'ydi (%s-fasl %s-qism, urinish %d/%d); "
                                        "%d soniya kutiladi",
                                        season,
                                        ep,
                                        attempt,
                                        RATE_LIMIT_RETRIES,
                                        RATE_LIMIT_WAIT_SEC,
                                    )
                                    last_video_msg = None
                                    await _close_conv()
                                    await asyncio.sleep(RATE_LIMIT_WAIT_SEC)

                            last_video_msg = video_msg
                            saved.append((season, ep, msg_id))
                            season_count += 1
                            if progress_callback and len(saved) % 5 == 0:
                                await progress_callback(len(saved), season, ep)
                            await asyncio.sleep(0.25)
                        except AsilmediaDailyLimitError as exc:
                            stop_reason = str(exc)
                            raise
                        except AsilmediaItemNotFoundError:
                            break
                        except Exception as exc:
                            if saved:
                                stop_reason = str(exc)
                                return saved, stop_reason
                            raise
                finally:
                    await _close_conv()

                if season_count == 0:
                    break

        return saved, stop_reason

    @staticmethod
    async def _send_reply_button(
        conv: Any, last_msg: Message | None, label_keyword: str, fallback_text: str
    ) -> Message:
        if last_msg is not None and last_msg.buttons:
            for row in last_msg.buttons:
                for btn in row:
                    btn_text = (getattr(btn, "text", "") or "").strip()
                    if label_keyword.lower() in btn_text.lower() and not getattr(btn, "url", None):
                        await conv.send_message(btn_text)
                        return await conv.get_response(timeout=30)
        await conv.send_message(fallback_text)
        return await conv.get_response(timeout=30)

    async def upload_storage_movie_to_public_bot(
        self,
        *,
        public_bot_username: str,
        storage_chat_id: int,
        storage_message_id: int,
        start_code: int,
        movie_title: str,
        movie_caption: str = "",
        max_code_attempts: int = 15,
    ) -> int:
        """
        Upload a movie from storage_chat_id to @UzKinoMov1eBot via its admin reply menu:
        /start -> 🗄️ Boshqaruv -> 🎬 Kinolar -> 📥 Kino yuklash -> <code> -> <video>.
        """
        await self._ensure_connected()
        storage_msg = await self.client.get_messages(storage_chat_id, ids=storage_message_id)
        if storage_msg is None or not storage_msg.media:
            raise PublicBotUploadError(
                f"Storage message {storage_message_id} in {storage_chat_id} has no media"
            )

        async with self._bot_lock:
            async with self.client.conversation(public_bot_username, timeout=60) as conv:
                await conv.send_message("/start")
                msg = await conv.get_response(timeout=30)

                msg = await self._send_reply_button(conv, msg, "boshqaruv", "🗄️ Boshqaruv")
                if (
                    "admin" not in (msg.raw_text or "").lower()
                    and "bo'lim" not in (msg.raw_text or "").lower()
                    and "bolim" not in (msg.raw_text or "").lower()
                ):
                    raise PublicBotUploadError(
                        f"@{public_bot_username} admin paneli ochilmadi: {(msg.raw_text or '')[:200]}"
                    )

                msg = await self._send_reply_button(conv, msg, "kinolar", "🎬 Kinolar")
                msg = await self._send_reply_button(conv, msg, "kino yuklash", "📥 Kino yuklash")

                accepted_code: int | None = None
                candidate_code = start_code
                for _ in range(max_code_attempts):
                    await conv.send_message(str(candidate_code))
                    msg = await conv.get_response(timeout=30)
                    resp_low = (msg.raw_text or "").lower()
                    if any(w in resp_low for w in ("qabul qilindi", "kinoni kiriting", "video", "yuboring")):
                        accepted_code = candidate_code
                        break
                    if any(w in resp_low for w in ("band", "mavjud", "allaqachon", "boshqa kod")):
                        logger.info(
                            "Code %s is taken in @%s, trying %s",
                            candidate_code,
                            public_bot_username,
                            candidate_code + 1,
                        )
                        candidate_code += 1
                        continue
                    raise PublicBotUploadError(
                        f"@{public_bot_username} kodni qabul qilmadi ({candidate_code}): {(msg.raw_text or '')[:200]}"
                    )

                if accepted_code is None:
                    raise PublicBotUploadError(
                        f"@{public_bot_username} da bo'sh kod topilmadi ({start_code}..{candidate_code})"
                    )

                upload_caption = movie_caption or f"🎬 {movie_title}"
                await conv.send_file(storage_msg.media, caption=upload_caption[:1024])
                msg = await conv.get_response(timeout=60)

                for _ in range(4):
                    resp_low = (msg.raw_text or "").lower()
                    if any(
                        w in resp_low
                        for w in ("yuklandi", "saqlandi", "muvaffaqiyatli", "qo'shildi", "qoshildi", "tayyor")
                    ):
                        logger.info("Uploaded movie code=%s to @%s", accepted_code, public_bot_username)
                        return accepted_code

                    if any(w in resp_low for w in ("nomini", "nom", "tavsif", "izoh", "ma'lumot")):
                        await conv.send_message(movie_title)
                        msg = await conv.get_response(timeout=30)
                        continue

                    if msg.buttons:
                        clicked = False
                        for r_idx, row in enumerate(msg.buttons):
                            for c_idx, btn in enumerate(row):
                                btext = (getattr(btn, "text", "") or "").lower()
                                if any(w in btext for w in ("tasdiq", "saqlash", "ha", "✅")) and not getattr(
                                    btn, "url", None
                                ):
                                    await msg.click(r_idx, c_idx)
                                    msg = await _wait_next_bot_event(conv, timeout=30)
                                    clicked = True
                                    break
                            if clicked:
                                break
                        if clicked:
                            continue

                    break

                return accepted_code

    def public_bot_session(
        self,
        *,
        bot_username: str,
        storage_chat_id: int | None = None,
        storage_message_ids: list[int] | None = None,
        captions: list[str] | None = None,
    ) -> PublicBotSession:
        """Gemini agenti uchun public bot bilan sessiya (async with bilan ishlating)."""
        return PublicBotSession(
            self,
            bot_username,
            storage_chat_id=storage_chat_id,
            storage_message_ids=storage_message_ids,
            captions=captions,
        )

    # ------------------------------------------------------------------
    # (Eski usul) Serialni BITTA kod ostida yuklash: public bot «📦 Ko'p kino yuklash» rejimi
    # ------------------------------------------------------------------
    async def _last_msg_id(self, bot_username: str) -> int:
        msgs = await self.client.get_messages(bot_username, limit=1)
        return msgs[0].id if msgs else 0

    async def _poll_new_bot_message(
        self,
        bot_username: str,
        min_id: int,
        *,
        timeout: float = 30.0,
    ) -> Message:
        """`min_id` dan keyin botdan kelgan eng oxirgi yangi xabarni kutadi."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while loop.time() < deadline:
            msgs = await self.client.get_messages(bot_username, limit=6)
            incoming = [m for m in msgs if not m.out and m.id > min_id]
            if incoming:
                return max(incoming, key=lambda m: m.id)
            await asyncio.sleep(1.2)
        raise PublicBotUploadError(f"@{bot_username} {int(timeout)} soniya ichida javob bermadi")

    async def _press_menu_button(
        self,
        conv: Any,
        last_msg: Message | None,
        keyword: str,
        fallback_text: str,
    ) -> Message:
        """Reply-menyudagi tugmani (matni `keyword` ni o'z ichiga olgan) bosadi: tugma matnini yuboradi."""
        text_to_send = fallback_text
        pos = _find_button_pos(last_msg, keyword)
        if pos is not None and last_msg is not None:
            text_to_send = (getattr(last_msg.buttons[pos[0]][pos[1]], "text", "") or fallback_text).strip()
        await conv.send_message(text_to_send)
        return await conv.get_response(timeout=30)

    async def upload_storage_series_to_public_bot(
        self,
        *,
        public_bot_username: str,
        storage_chat_id: int,
        storage_message_ids: list[int],
        start_code: int,
        series_title: str,
        captions: list[str] | None = None,
        max_code_attempts: int = 15,
    ) -> int:
        """
        Serialning barcha qismlarini public botga BITTA kod ostida yuklaydi:
        /start -> 🗄️ Boshqaruv -> 🎬 Kinolar -> 📦 Ko'p kino yuklash -> videolar ketma-ket ->
        «✅ Yakunlash» -> kod -> «🔓 Hammaga».
        Qabul qilingan kodni qaytaradi.
        """
        if not storage_message_ids:
            raise PublicBotUploadError("Yuklash uchun qismlar yo'q")

        await self._ensure_connected()
        stored = await self.client.get_messages(storage_chat_id, ids=storage_message_ids)
        medias: list[Any] = []
        for mid, stored_msg in zip(storage_message_ids, stored):
            if stored_msg is None or not stored_msg.media:
                raise PublicBotUploadError(f"Storage message {mid} in {storage_chat_id} has no media")
            medias.append(stored_msg.media)
        total = len(medias)

        async with self._bot_lock:
            async with self.client.conversation(public_bot_username, timeout=60) as conv:
                await conv.send_message("/start")
                msg = await conv.get_response(timeout=30)
                msg = await self._press_menu_button(conv, msg, "boshqaruv", "🗄️ Boshqaruv")
                low = _norm_text(msg.raw_text)
                if "admin" not in low and "bo'lim" not in low and "bolim" not in low:
                    raise PublicBotUploadError(
                        f"@{public_bot_username} admin paneli ochilmadi: {(msg.raw_text or '')[:200]}"
                    )
                msg = await self._press_menu_button(conv, msg, "kinolar", "🎬 Kinolar")
                msg = await self._press_menu_button(conv, msg, "ko'p kino", "📦 Ko'p kino yuklash")
                low = _norm_text(msg.raw_text)
                if "ko'p kino" not in low and "ketma-ket" not in low:
                    raise PublicBotUploadError(
                        f"@{public_bot_username} «Ko'p kino yuklash» rejimini ochmadi: {(msg.raw_text or '')[:200]}"
                    )

                # 1) Videolarni ketma-ket yuboramiz (har biridan keyin botning tasdig'ini kutamiz).
                for idx, media in enumerate(medias, start=1):
                    caption = (
                        captions[idx - 1]
                        if captions and idx - 1 < len(captions) and captions[idx - 1]
                        else f"🎬 {series_title}\n📺 {idx}-qism"
                    )
                    await conv.send_file(media, caption=caption[:1024])
                    try:
                        await _wait_next_bot_event(conv, timeout=60)
                    except asyncio.TimeoutError:
                        logger.warning("@%s %d/%d video uchun tasdiq bermadi", public_bot_username, idx, total)
                    await asyncio.sleep(0.6)

            # 2) «✅ Yakunlash (N)» tugmasi bor eng oxirgi xabarni topamiz (hammasi qabul qilinishini kutib).
            finish_msg: Message | None = None
            accepted_count: int | None = None
            for _ in range(12):
                recent = await self.client.get_messages(public_bot_username, limit=15)
                for m in recent:  # eng yangisidan boshlab
                    if not m.out and _find_button_pos(m, "yakunlash") is not None:
                        finish_msg = m
                        count_match = _TOTAL_COUNT_RE.search(m.raw_text or "")
                        accepted_count = int(count_match.group(1)) if count_match else None
                        if accepted_count is None:
                            btn_pos = _find_button_pos(m, "yakunlash")
                            btn_text = getattr(m.buttons[btn_pos[0]][btn_pos[1]], "text", "") if btn_pos else ""
                            digits = re.search(r"\((\d+)\)", btn_text)
                            accepted_count = int(digits.group(1)) if digits else None
                        break
                if finish_msg is not None and (accepted_count is None or accepted_count >= total):
                    break
                await asyncio.sleep(3)

            if finish_msg is None:
                raise PublicBotUploadError(f"@{public_bot_username} da «Yakunlash» tugmasi topilmadi")
            if accepted_count is not None and accepted_count < total:
                raise PublicBotUploadError(
                    f"@{public_bot_username} faqat {accepted_count}/{total} video qabul qildi; yuklash to'xtatildi"
                )

            # 3) Yakunlash -> kod so'raydi.
            min_id = await self._last_msg_id(public_bot_username)
            pos = _find_button_pos(finish_msg, "yakunlash")
            assert pos is not None
            await finish_msg.click(pos[0], pos[1])
            reply = await self._poll_new_bot_message(public_bot_username, min_id, timeout=30)
            if "kod" not in _norm_text(reply.raw_text):
                raise PublicBotUploadError(
                    f"@{public_bot_username} kod so'ramadi: {(reply.raw_text or '')[:200]}"
                )

            # 4) Kodni yuboramiz (band bo'lsa, keyingisini sinaymiz).
            accepted_code: int | None = None
            candidate_code = start_code
            for _ in range(max_code_attempts):
                sent = await self.client.send_message(public_bot_username, str(candidate_code))
                reply = await self._poll_new_bot_message(public_bot_username, sent.id, timeout=30)
                reply_low = _norm_text(reply.raw_text)
                if "holatini tanlang" in reply_low or _find_button_pos(reply, "hammaga") is not None:
                    accepted_code = candidate_code
                    break
                if any(w in reply_low for w in ("band", "mavjud", "allaqachon", "boshqa kod")):
                    logger.info("Code %s is taken in @%s, trying %s", candidate_code, public_bot_username, candidate_code + 1)
                    candidate_code += 1
                    continue
                raise PublicBotUploadError(
                    f"@{public_bot_username} kodni qabul qilmadi ({candidate_code}): {(reply.raw_text or '')[:200]}"
                )
            if accepted_code is None:
                raise PublicBotUploadError(
                    f"@{public_bot_username} da bo'sh kod topilmadi ({start_code}..{candidate_code})"
                )

            # 5) «🔓 Hammaga» ni tanlaymiz.
            hammaga_pos = _find_button_pos(reply, "hammaga")
            if hammaga_pos is None:
                raise PublicBotUploadError("«Hammaga» tugmasi topilmadi")
            min_id = await self._last_msg_id(public_bot_username)
            await reply.click(hammaga_pos[0], hammaga_pos[1])

            # 6) Yakuniy javobni tekshiramiz (nom so'rasa, beramiz).
            for _ in range(4):
                await asyncio.sleep(3)
                recent = await self.client.get_messages(public_bot_username, limit=6)
                texts = [_norm_text(m.raw_text) for m in recent if not m.out and m.id > min_id]
                joined = " ".join(texts)
                if any(w in joined for w in ("yuklandi", "saqlandi", "muvaffaqiyatli", "qo'shildi", "tayyor")):
                    logger.info("Uploaded series (%d videos) code=%s to @%s", total, accepted_code, public_bot_username)
                    return accepted_code
                if any(w in joined for w in ("nomini", "nom kiriting", "tavsif", "izoh")):
                    sent = await self.client.send_message(public_bot_username, series_title)
                    min_id = sent.id
                    continue
                break

            logger.warning(
                "Serial kod=%s ga yuklandi, lekin yakuniy tasdiq matni tanilmadi (@%s)",
                accepted_code,
                public_bot_username,
            )
            return accepted_code


class UserbotPool:
    """
    Coordinates the primary Userbot plus any admin-linked Userbot accounts.
    Automatically rotates to the next healthy account when Asilmedia's daily limit is hit.
    """

    def __init__(
        self,
        *,
        primary: UserbotService,
        db: Database,
        api_id: int,
        api_hash: str,
    ) -> None:
        self.primary = primary
        self.db = db
        self.api_id = api_id
        self.api_hash = api_hash
        self._extra_services: dict[int, UserbotService] = {}
        self._primary_cooldown_until: datetime | None = None

    async def start(self) -> None:
        await self.primary.start()
        for acc in await self.db.list_userbot_accounts():
            try:
                svc = UserbotService(
                    session_name=f"linked_{acc.id}",
                    api_id=self.api_id,
                    api_hash=self.api_hash,
                    string_session=acc.string_session,
                    label=acc.label,
                )
                await svc.start()
                self._extra_services[acc.id] = svc
            except Exception as exc:
                logger.warning("Failed starting linked userbot %s (%s): %s", acc.id, acc.label, exc)

    async def stop(self) -> None:
        await self.primary.stop()
        for svc in self._extra_services.values():
            try:
                await svc.stop()
            except Exception:
                pass
        self._extra_services.clear()

    async def add_runtime_account(self, record: UserbotAccountRecord) -> None:
        old = self._extra_services.pop(record.id, None)
        if old is not None:
            await old.stop()
        svc = UserbotService(
            session_name=f"linked_{record.id}",
            api_id=self.api_id,
            api_hash=self.api_hash,
            string_session=record.string_session,
            label=record.label,
        )
        await svc.start()
        self._extra_services[record.id] = svc

    async def remove_runtime_account(self, account_id: int) -> None:
        svc = self._extra_services.pop(account_id, None)
        if svc is not None:
            await svc.stop()

    async def _available_candidates(self) -> list[tuple[int | None, UserbotService]]:
        now = datetime.now(timezone.utc)
        candidates: list[tuple[int | None, UserbotService]] = []

        if self._primary_cooldown_until is None or self._primary_cooldown_until <= now:
            candidates.append((None, self.primary))

        for acc in await self.db.list_userbot_accounts():
            svc = self._extra_services.get(acc.id)
            if svc is None:
                continue
            if acc.cooldown_until:
                try:
                    cd = datetime.fromisoformat(acc.cooldown_until)
                    if cd > now:
                        continue
                except ValueError:
                    pass
            candidates.append((acc.id, svc))

        return candidates

    async def _mark_cooldown(self, account_id: int | None, retry_after_seconds: int) -> None:
        until = datetime.now(timezone.utc) + timedelta(seconds=max(60, retry_after_seconds))
        if account_id is None:
            self._primary_cooldown_until = until
        else:
            await self.db.set_userbot_cooldown(account_id, until.isoformat())

    async def _record_success(self, account_id: int | None, count: int = 1) -> None:
        if account_id is not None:
            await self.db.record_userbot_usage(account_id, count)

    async def get_pool_status(self) -> list[dict[str, Any]]:
        now = datetime.now(timezone.utc)
        rows: list[dict[str, Any]] = [
            {
                "id": None,
                "label": f"{self.primary.label} (asosiy)",
                "cooldown_until": self._primary_cooldown_until.isoformat()
                if self._primary_cooldown_until and self._primary_cooldown_until > now
                else None,
            }
        ]
        for acc in await self.db.list_userbot_accounts():
            cd = None
            if acc.cooldown_until:
                try:
                    if datetime.fromisoformat(acc.cooldown_until) > now:
                        cd = acc.cooldown_until
                except ValueError:
                    pass
            rows.append(
                {
                    "id": acc.id,
                    "label": acc.label,
                    "owner_admin_id": acc.owner_admin_id,
                    "daily_count": acc.daily_count,
                    "cooldown_until": cd,
                }
            )
        return rows

    async def download_group_video(
        self, chat_id: int, message_id: int, dest_path: Path
    ) -> Path:
        return await self.primary.download_group_video(chat_id, message_id, dest_path)

    async def upload_storage_movie_to_public_bot(self, **kwargs: Any) -> int:
        return await self.primary.upload_storage_movie_to_public_bot(**kwargs)

    async def upload_storage_series_to_public_bot(self, **kwargs: Any) -> int:
        return await self.primary.upload_storage_series_to_public_bot(**kwargs)

    def public_bot_session(self, **kwargs: Any) -> PublicBotSession:
        return self.primary.public_bot_session(**kwargs)

    async def fetch_movie_to_storage(self, **kwargs: Any) -> int:
        candidates = await self._available_candidates()
        if not candidates:
            raise AsilmediaDailyLimitError(
                "Barcha ulangan Telegram akkauntlarda Asilmedia kunlik limiti tugagan! /accounts orqali tekshiring."
            )
        last_limit_err: AsilmediaDailyLimitError | None = None
        for acc_id, svc in candidates:
            try:
                msg_id = await svc.fetch_movie_to_storage(
                    **kwargs,
                    relay_service=self.primary if acc_id is not None else None,
                )
                await self._record_success(acc_id, 1)
                return msg_id
            except AsilmediaDailyLimitError as exc:
                last_limit_err = exc
                logger.warning("Account %s hit Asilmedia daily limit; switching to next account...", svc.label)
                await self._mark_cooldown(acc_id, exc.retry_after_seconds)
                continue
        raise AsilmediaDailyLimitError(
            f"Barcha akkauntlar kunlik limitga yetdi: {last_limit_err}"
        )

    async def fetch_episode_range_to_storage(
        self,
        *,
        bot_username: str,
        storage_chat_id: int,
        start_payload: str | None = None,
        fallback_query: str | None = None,
        preferred_quality: str = "720p",
        target_season: int = 1,
        episode_start: int = 1,
        episode_end: int = 1,
        base_title: str = "",
    ) -> list[tuple[int, int]]:
        candidates = await self._available_candidates()
        if not candidates:
            raise AsilmediaDailyLimitError(
                "Barcha ulangan Telegram akkauntlarda Asilmedia kunlik limiti tugagan!"
            )
        collected: list[tuple[int, int]] = []
        next_ep = episode_start
        for acc_id, svc in candidates:
            if next_ep > episode_end:
                break
            try:
                part = await svc.fetch_episode_range_to_storage(
                    bot_username=bot_username,
                    storage_chat_id=storage_chat_id,
                    start_payload=start_payload,
                    fallback_query=fallback_query,
                    preferred_quality=preferred_quality,
                    target_season=target_season,
                    episode_start=next_ep,
                    episode_end=episode_end,
                    base_title=base_title,
                    relay_service=self.primary if acc_id is not None else None,
                )
                collected.extend(part)
                await self._record_success(acc_id, len(part))
                if part:
                    next_ep = part[-1][0] + 1
                break
            except AsilmediaDailyLimitError as exc:
                logger.warning("Account %s hit limit during range fetch; rotating...", svc.label)
                await self._mark_cooldown(acc_id, exc.retry_after_seconds)
                continue

        if not collected:
            raise AsilmediaDailyLimitError("Barcha akkauntlar kunlik limitga yetgan.")
        return collected

    async def fetch_all_series_to_storage(
        self,
        *,
        bot_username: str,
        storage_chat_id: int,
        start_payload: str | None = None,
        fallback_query: str | None = None,
        preferred_quality: str = "720p",
        base_title: str = "",
        max_episodes: int = 36,
        max_seasons: int = 12,
        progress_callback: Any | None = None,
    ) -> tuple[list[tuple[int, int, int]], str | None]:
        candidates = await self._available_candidates()
        if not candidates:
            raise AsilmediaDailyLimitError(
                "Barcha ulangan Telegram akkauntlarda Asilmedia kunlik limiti tugagan!"
            )

        collected: list[tuple[int, int, int]] = []
        seen_media_ids: set[int] = set()
        start_season = 1
        start_episode = 1
        stop_reason: str | None = None

        for acc_id, svc in candidates:
            remaining = max_episodes - len(collected)
            if remaining <= 0:
                break
            try:
                part, part_reason = await svc.fetch_all_series_to_storage(
                    bot_username=bot_username,
                    storage_chat_id=storage_chat_id,
                    start_payload=start_payload,
                    fallback_query=fallback_query,
                    preferred_quality=preferred_quality,
                    base_title=base_title,
                    max_episodes=remaining,
                    max_seasons=max_seasons,
                    start_season=start_season,
                    start_episode=start_episode,
                    seen_media_ids=seen_media_ids,
                    progress_callback=progress_callback,
                    relay_service=self.primary if acc_id is not None else None,
                )
                collected.extend(part)
                await self._record_success(acc_id, len(part))
                stop_reason = part_reason
                if part_reason and is_asilmedia_limit_message(part_reason):
                    await self._mark_cooldown(acc_id, parse_asilmedia_limit_wait_seconds(part_reason))
                    if part:
                        start_season, start_episode, _ = part[-1]
                        start_episode += 1
                    continue
                break
            except AsilmediaDailyLimitError as exc:
                logger.warning("Account %s hit limit in series download; rotating...", svc.label)
                await self._mark_cooldown(acc_id, exc.retry_after_seconds)
                stop_reason = str(exc)
                continue

        if not collected:
            raise AsilmediaDailyLimitError(stop_reason or "Barcha akkauntlar kunlik limitga yetdi.")
        return collected, stop_reason