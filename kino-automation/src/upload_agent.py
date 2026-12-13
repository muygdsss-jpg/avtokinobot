from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from typing import Any, Protocol

from src.userbot_client import BotScreen, PublicBotUploadError

logger = logging.getLogger(__name__)

_APOS_RE = re.compile(r"[ʻʼ‘’`´′]")
_EMPTY_RE = re.compile(r"^[\-—–‒−]+$")
_SUGGESTED_CODE_RE = re.compile(r"(\d{3,6})\s*ni ishlatish", re.IGNORECASE)
_EMPTY_CODE_RE = re.compile(r"bo['ʻʼ‘’`´′]?sh\s+kod\s*:\s*(\d{3,6})", re.IGNORECASE)
_KOD_RE = re.compile(r"\bkod\s*[:·.]?\s*(\d{3,6})", re.IGNORECASE)
_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]+")
_TITLE_KEYS = {"title", "name", "nom", "nomi", "movie", "kino"}
_APOS_CHARS = ("ʻ", "’", "ʼ", "‘", "`", "´", "′", "'")


class BotSession(Protocol):
    videos_total: int
    videos_sent: int

    async def screen(self, n: int = 3) -> BotScreen: ...

    async def send_text(self, text: str) -> None: ...

    async def click(self, label: str) -> bool: ...

    async def send_video(self) -> bool: ...


def _norm(text: str | None) -> str:
    return _APOS_RE.sub("'", (text or "").lower()).strip()


def _latest_text(screen: BotScreen) -> str:
    messages = getattr(screen, "messages", None) or []
    for msg in reversed(messages):
        raw = (getattr(msg, "text", None) or "").strip()
        if raw:
            return raw
    return screen.as_text()


def _title_from(facts: dict[str, Any]) -> str:
    found: list[tuple[str, str]] = []

    def walk(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                child = f"{prefix}.{key}" if prefix else str(key)
                walk(child, item)
            return
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            return
        text = str(value).strip()
        if text and prefix:
            found.append((prefix, text))

    for key, value in facts.items():
        walk(str(key), value)
    for key, text in found:
        if key.split(".")[-1].lower() in _TITLE_KEYS:
            return text[:300]
    return ""


def _nom_empty(text: str) -> bool:
    match = re.search(r"Nom\s*:\s*(.+)", text)
    if not match:
        return True
    value = match.group(1).strip().splitlines()[0].strip()
    return value == "" or bool(_EMPTY_RE.match(value))


def _suggested_code(text: str) -> int | None:
    match = _SUGGESTED_CODE_RE.search(text) or _EMPTY_CODE_RE.search(text)
    if not match:
        return None
    return int(match.group(1))


def _flat(text: str) -> str:
    text = _EMOJI_RE.sub(" ", text or "")
    text = _norm(text).replace("'", "")
    return re.sub(r"\s+", " ", text).strip()


def _buttons_in(text: str) -> list[str]:
    """as_text() ichidagi oxirgi 'inline tugmalar:' ro'yxati."""
    match = None
    for found in re.finditer(r"inline tugmalar\s*:\s*", text or "", flags=re.IGNORECASE):
        match = found
    if match is None:
        return []
    tail = text[match.end():]
    tail = re.split(r"\[xabar", tail, maxsplit=1)[0]
    bracketed = re.findall(r"\[([^\]\n]+)\]", tail)
    if bracketed:
        return [item.strip() for item in bracketed if item.strip()]
    found: list[str] = []
    for chunk in re.split(r"\s*(?:\||\n|•)\s*", tail):
        chunk = chunk.strip(" \t-")
        if chunk:
            found.append(chunk)
    return found


def _expand_label(label: str) -> list[str]:
    """Uzbek apostrofi (oʻ / o’ / o') bir xil emas. Hammasi sinab ko'riladi."""
    out: list[str] = []

    def add(value: str) -> None:
        value = value.strip()
        if value and value not in out:
            out.append(value)

    base = _APOS_RE.sub("'", label.strip())
    bare = _EMOJI_RE.sub("", base).strip()
    forms = [bare] if bare else []
    if "'" in bare:
        forms = [bare.replace("'", apo) for apo in _APOS_CHARS]
        forms.append(bare.replace("'", ""))
    pencils = ("✏️", "✏", "📝")
    for form in forms:
        add(form)
    if bare and bare != base:
        add(base)
    for form in forms:
        if not _EMOJI_RE.search(form):
            for icon in pencils:
                add(f"{icon} {form}")
    return out


async def _press(session: BotSession, screen_text: str, *labels: str) -> str | None:
    wanted = [_flat(label) for label in labels if label.strip()]
    exact: list[str] = []
    for button in _buttons_in(screen_text):
        flat = _flat(button)
        if any(flat == item for item in wanted):
            exact.append(button)
    tried: set[str] = set()
    for label in exact:
        if label in tried:
            continue
        tried.add(label)
        if await session.click(label):
            return label
    for label in labels:
        for variant in _expand_label(label):
            if variant in tried:
                continue
            tried.add(variant)
            if await session.click(variant):
                return variant
    return None


class PublicBotAgent:
    """UzKinoMovie menyusini Gemini siz, videodagi tartibda boshqaradi."""

    def __init__(self, gemini: Any, playbook_path: Path, max_steps: int = 24) -> None:
        self.gemini = gemini
        self.playbook_path = Path(playbook_path)
        self.max_steps = max_steps

    async def upload(
        self,
        session: BotSession,
        *,
        bot_username: str,
        facts: dict[str, Any],
        is_series: bool,
        wanted_code: int | None = None,
    ) -> int:
        if is_series or session.videos_total != 1:
            raise PublicBotUploadError(
                "Bu yo'l faqat bitta kino uchun yozilgan: Boshqaruv → Kinolar → "
                "Kino / Serial / Drama yuklash → Kino → Bitta kino → video → nom → Hammaga."
            )
        title = _title_from(facts)
        if not title:
            raise PublicBotUploadError("Kino nomi facts ichida yo'q (title/nom).")

        accepted = wanted_code
        name_sent = False
        saved_click: str | None = None
        last_screen = ""
        same_screen = 0
        history: list[str] = []

        for step in range(1, self.max_steps + 1):
            screen = await session.screen(3)
            latest = _latest_text(screen)
            low = _norm(latest)
            if low == last_screen:
                same_screen += 1
            else:
                last_screen = low
                same_screen = 0
            action, detail = self._decide(
                latest,
                low,
                session=session,
                title=title,
                wanted_code=wanted_code,
                accepted=accepted,
                name_sent=name_sent,
                saved_click=saved_click,
            )
            limit = 12 if action == "wait" else 3
            if same_screen >= limit:
                raise await self._stuck(session, "ekran o'zgarmadi", history, bot_username)

            logger.info("UzKino step %s: %s %s", step, action, detail)
            if action == "done":
                history.append(f"{step}. tayyor, kod {detail}")
                return int(detail)
            if action == "wait":
                history.append(f"{step}. kutish ({detail})")
                await asyncio.sleep(2)
                continue
            if action == "send_video":
                await session.send_video()
                history.append(f"{step}. video yuborildi ({session.videos_sent}/{session.videos_total})")
                await asyncio.sleep(2)
                continue
            if action == "send_text":
                await session.send_text(detail)
                if detail == title:
                    name_sent = True
                elif detail.isdigit():
                    accepted = int(detail)
                history.append(f"{step}. matn {detail!r}")
                await asyncio.sleep(1.2)
                continue
            if action == "click":
                pressed = await _press(session, screen.as_text(), *detail.split("|"))
                history.append(f"{step}. click {detail!r}: {pressed or 'topilmadi'}")
                if pressed is None:
                    raise await self._stuck(session, f"Tugma topilmadi: {detail}", history, bot_username)
                if "ni ishlatish" in _norm(pressed):
                    code = _suggested_code(pressed) or _suggested_code(latest)
                    if code:
                        accepted = code
                if "hammaga" in _norm(pressed):
                    saved_click = pressed
                await asyncio.sleep(1.2)
                continue
            raise await self._stuck(session, f"Noma'lum qadam: {action}", history, bot_username)

        raise await self._stuck(session, f"{self.max_steps} qadamda tugallanmadi", history, bot_username)

    def _decide(
        self,
        latest: str,
        low: str,
        *,
        session: BotSession,
        title: str,
        wanted_code: int | None,
        accepted: int | None,
        name_sent: bool,
        saved_click: str | None,
    ) -> tuple[str, str]:
        if saved_click and any(word in low for word in ("muvaffaqiyatli", "saqlandi", "qoshildi", "qo'shildi", "yuklandi")):
            code = accepted or self._code_in(latest)
            if code:
                return "done", str(code)
        if saved_click and "saqlash:" not in low and "nomini yozing" not in low:
            code = accepted or self._code_in(latest)
            if code and "video qabul qilindi" not in low:
                return "done", str(code)
            if code:
                return "wait", "saqlangach kod kutilmoqda"

        if "videosini yuboring" in low or "video yuboring" in low:
            if session.videos_sent < session.videos_total:
                return "send_video", ""
            return "wait", "video qabul qilinishi kutilmoqda"

        if "nomini yozing" in low:
            return "send_text", title

        if "video qabul qilindi" in low or "saqlash:" in low:
            if _nom_empty(latest) and not name_sent:
                return "click", "Nom qo'shish|✏️ Nom qo'shish|📝 Nom qo'shish"
            return "click", "Hammaga|🔒 Hammaga"

        if "kodini yozing" in low or "bo'sh kod" in low or "ni ishlatish" in low:
            suggested = _suggested_code(latest)
            if wanted_code and suggested != wanted_code:
                return "send_text", str(wanted_code)
            if suggested:
                return "click", f"{suggested} ni ishlatish|✅ {suggested} ni ishlatish"
            if wanted_code:
                return "send_text", str(wanted_code)
            return "wait", "bo'sh kod kutilmoqda"

        if "nima yuklaysiz" in low:
            return "click", "Kino|🎬 Kino"

        if "bitta kino" in low and "variantlar" in low:
            return "click", "Bitta kino|📌 Bitta kino"

        if "kinolar bo'limi" in low or "jami:" in low and "ta kod" in low:
            return "click", "Kino / Serial / Drama yuklash|➕ Kino / Serial / Drama yuklash"

        if "admin panel" in low or "kerakli bo'limni tanlang" in low:
            return "click", "Kinolar|🎬 Kinolar"

        if saved_click:
            return "wait", "yakuniy javob kutilmoqda"
        return "click", "Boshqaruv"

    @staticmethod
    def _code_in(text: str) -> int | None:
        match = _KOD_RE.search(text)
        if match:
            return int(match.group(1))
        return _suggested_code(text)

    async def learn(self, session: BotSession, *, kind: str, bot_username: str) -> dict[str, Any]:
        del session, bot_username
        return {
            "kind": kind,
            "summary_uz": (
                "Gemini o'chirilgan. Kino: Boshqaruv, Kinolar, Kino / Serial / Drama yuklash, "
                "Kino, Bitta kino, bo'sh kod, video, Nom qo'shish, Hammaga."
            ),
            "steps": [
                {"screen": "asosiy", "action": "Boshqaruv"},
                {"screen": "admin panel", "action": "Kinolar"},
                {"screen": "kinolar bo'limi", "action": "Kino / Serial / Drama yuklash"},
                {"screen": "nima yuklaysiz", "action": "Kino"},
                {"screen": "kino turi", "action": "Bitta kino"},
                {"screen": "bo'sh kod", "action": "taklif qilingan kodni ishlatish"},
                {"screen": "video so'rovi", "action": "videoni yuborish"},
                {"screen": "saqlash", "action": "Nom qo'shish, keyin Hammaga"},
            ],
        }

    async def _stuck(self, session: BotSession, reason: str, history: list[str], bot_username: str) -> PublicBotUploadError:
        try:
            screen_text = (await session.screen(3)).as_text()
        except Exception:
            screen_text = "(ekran o'qilmadi)"
        lines = [
            f"@{bot_username} ga yuklash to'xtadi: {reason}",
            "",
            "Botning oxirgi xabari:",
            screen_text,
            "",
            "Qadamlar:",
            *history[-8:],
        ]
        return PublicBotUploadError("\n".join(lines))