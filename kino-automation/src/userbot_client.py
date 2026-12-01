from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from telethon import TelegramClient
from telethon.sessions import StringSession
from telethon.tl.custom.message import Message

logger = logging.getLogger(__name__)


class AsilmediaBotError(RuntimeError):
    """Raised when Asilmedia bot cannot provide the requested movie."""


class AsilmediaDailyLimitError(AsilmediaBotError):
    """Raised when Asilmedia bot's daily 30-movie/episode limit is reached."""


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
    "⬅",
    "◀",
    "❌",
    "bosh sahifa",
    "asosiy menyu",
)

_SEASON_ANY_RE = re.compile(r"\b(\d+)\s*[-]?\s*(?:fasl|mavsum|sezon|season)\b|(?:fasl|mavsum|sezon|season)\s*[-]?\s*(\d+)\b")
_EPISODE_ANY_RE = re.compile(r"\b(\d+)\s*[-]?\s*(?:qism|seriya|epizod|episode|part|ep)\b|(?:qism|seriya|epizod|episode|part|ep)\s*[-]?\s*(\d+)\b")
_RANGE_RE = re.compile(r"\b(\d+)\s*[-–]\s*(\d+)\b")
_QUALITY_ANY_RE = re.compile(r"\b(2160|1440|1080|720|480|360|240)\s*p?\b|\b(full\s*hd|hd|sd|mobile|mp4|mkv)\b")
_NEXT_PAGE_RE = re.compile(r"(?:keyingi|oldinga|next|➡|▶|⏭|>>|→)")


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

    # 1. Quality menu check (prefer quality if quality labels exist and no season/episode labels dominate)
    quality_buttons = [
        (r, c, t)
        for r, c, t in candidates
        if _QUALITY_ANY_RE.search(t.lower()) and not _SEASON_ANY_RE.search(t.lower()) and not _EPISODE_ANY_RE.search(t.lower())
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

        # Check range buttons like "1-10 qismlar"
        for r, c, t, _ in ep_candidates:
            range_match = _RANGE_RE.search(t)
            if range_match:
                start_n, end_n = int(range_match.group(1)), int(range_match.group(2))
                if start_n <= target_episode <= end_n:
                    return PickedButton(r, c, t, "episode")

        # Paginate forward if target_episode > highest episode number on this page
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

    # 5. Fallback: first non-skipped callback button (e.g. search result #1)
    r, c, t = candidates[0]
    return PickedButton(r, c, t, "fallback")


def _find_next_button(candidates: list[tuple[int, int, str]]) -> PickedButton | None:
    for r, c, t in candidates:
        if _NEXT_PAGE_RE.search(t.lower()):
            return PickedButton(r, c, t, "pagination")
    return None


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


class UserbotService:
    """Telethon userbot for downloading large group clips and fetching movies/series from Asilmedia's bot."""

    def __init__(
        self,
        session_name: str,
        api_id: int,
        api_hash: str,
        string_session: str | None = None,
    ) -> None:
        session: str | StringSession = (
            StringSession(string_session.strip())
            if string_session and string_session.strip()
            else session_name
        )
        self.client = TelegramClient(session, api_id, api_hash)
        self._bot_lock = asyncio.Lock()

    async def start(self) -> None:
        await self.client.start()
        me = await self.client.get_me()
        logger.info("Userbot started as %s (id=%s)", getattr(me, "username", None) or me.first_name, me.id)

    async def stop(self) -> None:
        await self.client.disconnect()

    async def _ensure_connected(self) -> None:
        if not self.client.is_connected():
            logger.warning("Userbot disconnected; reconnecting...")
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

    async def _fetch_single_video_unlocked(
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
    ) -> int:
        async with self.client.conversation(bot_username, timeout=45) as conv:
            if start_payload:
                await conv.send_message(f"/start {start_payload}")
            else:
                await conv.send_message(str(fallback_query))

            msg = await conv.get_response(timeout=30)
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
                    sent = await self.client.send_message(
                        storage_chat_id,
                        message=storage_caption,
                        file=msg.media,
                    )
                    logger.info(
                        "Saved video from @%s to storage %s (msg_id=%s)",
                        bot_username,
                        storage_chat_id,
                        sent.id,
                    )
                    return sent.id

                msg_text = msg.raw_text or ""
                text_low = msg_text.lower()
                if any(
                    w in text_low
                    for w in ("kunlik limit", "limit tugadi", "30 ta", "ertaga qayta", "cheklov tugagach")
                ):
                    raise AsilmediaDailyLimitError(
                        f"@{bot_username} kunlik 30 ta yuklash limitiga yetdi: {msg_text[:200]}"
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
                        "Clicking @%s [%s] button %r",
                        bot_username,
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
    ) -> int:
        """
        Navigate Asilmedia bot's menus (season -> episode -> quality) automatically
        and copy the received video directly into our private storage channel.
        """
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
        """
        Fetch a range of episodes (e.g. 1..5) for a given season into storage_chat_id.
        Returns a list of (episode_number, storage_message_id).
        """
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
                    )
                    saved.append((ep, msg_id))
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
        progress_callback: Any | None = None,
    ) -> tuple[list[tuple[int, int, int]], str | None]:
        """
        Walk through all available seasons and episodes in Asilmedia bot up to max_episodes
        (respecting the 30/day Asilmedia bot limit) and save them into storage_chat_id.
        Returns ([(season, episode, storage_msg_id), ...], stop_reason).
        """
        if not start_payload and not fallback_query:
            raise ValueError("Either start_payload or fallback_query must be provided")

        await self._ensure_connected()
        saved: list[tuple[int, int, int]] = []
        seen_media_ids: set[int] = set()
        stop_reason: str | None = None

        async with self._bot_lock:
            for season in range(1, max_seasons + 1):
                if len(saved) >= max_episodes:
                    stop_reason = f"Kunlik chegara ({max_episodes} ta qism) ga yetdi."
                    break

                season_count = 0
                for ep in range(1, 200):
                    if len(saved) >= max_episodes:
                        stop_reason = f"Kunlik chegara ({max_episodes} ta qism) ga yetdi."
                        break

                    caption = f"🎬 {base_title}\n📺 {season}-fasl, {ep}-qism ({preferred_quality})"
                    try:
                        msg_id = await self._fetch_single_video_unlocked(
                            bot_username=bot_username,
                            storage_chat_id=storage_chat_id,
                            start_payload=start_payload,
                            fallback_query=fallback_query,
                            preferred_quality=preferred_quality,
                            target_season=season,
                            target_episode=ep,
                            storage_caption=caption,
                            strict_match=(season > 1 or ep > 1),
                            seen_media_ids=seen_media_ids,
                        )
                        saved.append((season, ep, msg_id))
                        season_count += 1
                        if progress_callback and len(saved) % 5 == 0:
                            await progress_callback(len(saved), season, ep)
                        await asyncio.sleep(1.0)
                    except AsilmediaDailyLimitError as exc:
                        stop_reason = str(exc)
                        if not saved:
                            raise
                        return saved, stop_reason
                    except AsilmediaItemNotFoundError:
                        break
                    except Exception as exc:
                        if saved:
                            stop_reason = str(exc)
                            return saved, stop_reason
                        raise

                if season_count == 0:
                    break

        return saved, stop_reason

    @staticmethod
    async def _send_reply_button(conv: Any, last_msg: Message | None, label_keyword: str, fallback_text: str) -> Message:
        """Click a ReplyKeyboard button matching keyword if present, else send fallback_text."""
        if last_msg is not None and last_msg.buttons:
            for r_idx, row in enumerate(last_msg.buttons):
                for c_idx, btn in enumerate(row):
                    btn_text = (getattr(btn, "text", "") or "").strip()
                    if label_keyword.lower() in btn_text.lower() and not getattr(btn, "url", None):
                        # ReplyKeyboard click sends the button text; inline click triggers callback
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
        Automatically increments code if already taken and returns the accepted numeric code.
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
                if "admin" not in (msg.raw_text or "").lower() and "bo'lim" not in (msg.raw_text or "").lower() and "bolim" not in (msg.raw_text or "").lower():
                    raise PublicBotUploadError(
                        f"@{public_bot_username} admin paneli ochilmadi (Userbot akkaunti admin emasmi?): {(msg.raw_text or '')[:200]}"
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
                        logger.info("Code %s is taken in @%s, trying %s", candidate_code, public_bot_username, candidate_code + 1)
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
                    if any(w in resp_low for w in ("yuklandi", "saqlandi", "muvaffaqiyatli", "qo'shildi", "qoshildi", "tayyor")):
                        logger.info("Uploaded movie code=%s to @%s", accepted_code, public_bot_username)
                        return accepted_code

                    # If bot asks for title/description after video
                    if any(w in resp_low for w in ("nomini", "nom", "tavsif", "izoh", "ma'lumot")):
                        await conv.send_message(movie_title)
                        msg = await conv.get_response(timeout=30)
                        continue

                    # If bot shows an inline confirm button
                    if msg.buttons:
                        clicked = False
                        for r_idx, row in enumerate(msg.buttons):
                            for c_idx, btn in enumerate(row):
                                btext = (getattr(btn, "text", "") or "").lower()
                                if any(w in btext for w in ("tasdiq", "saqlash", "ha", "✅")) and not getattr(btn, "url", None):
                                    await msg.click(r_idx, c_idx)
                                    msg = await _wait_next_bot_event(conv, timeout=30)
                                    clicked = True
                                    break
                            if clicked:
                                break
                        if clicked:
                            continue

                    break

                logger.info(
                    "Finished upload sequence for code=%s on @%s (last msg: %r)",
                    accepted_code,
                    public_bot_username,
                    (msg.raw_text or "")[:120],
                )
                return accepted_code
