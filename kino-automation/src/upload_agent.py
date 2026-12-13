from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from src.userbot_client import BotScreen, PublicBotUploadError

logger = logging.getLogger(__name__)

_APOS_RE = re.compile(r"[ʻʼ‘’`´]")
_CODE_RE = re.compile(r"kod\D{0,14}(\d{3,6})", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9']{4,}")
_LONG_NUM_RE = re.compile(r"\d{3,}")

# Bu so'zlar bor tugmalarni agent HECH QACHON bosmaydi (o'chirish, ommaviy xabar, sozlamalar...).
_FORBIDDEN_BUTTON_WORDS = (
    "o'chir",
    "ochir",
    "delete",
    "remove",
    "udal",
    "tozala",
    "clear",
    "reset",
    "bloklash",
    "block",
    "broadcast",
    "xabar yubor",
    "xabarnoma",
    "reklama",
    "rassilka",
    "sozlama",
    "settings",
    "narx",
    "to'lov",
    "tolov",
    "admin qo'sh",
    "admin qosh",
)
_CANCEL_WORDS = ("bekor", "cancel")
_SKIP_TEXTS = {"-", "—", "yo'q", "yoq", "skip"}
_STOP_WORDS = {
    "kiriting",
    "yuboring",
    "tanlang",
    "bosing",
    "iltimos",
    "qiling",
    "yozing",
    "uchun",
    "bilan",
    "bolsa",
    "marhamat",
    "davom",
    "eting",
}
_GENERIC_WORDS = {"kino", "video", "videoni", "serial", "drama", "kod", "code", "bot"}

_ALLOWED_ACTIONS = {"click_button", "send_text", "send_video", "wait", "done", "abort"}
_SCRIPT_LIMIT = 40


class BotSession(Protocol):
    """Agent talab qiladigan minimal sessiya interfeysi (PublicBotSession shuni bajaradi)."""

    videos_total: int
    videos_sent: int

    async def screen(self, n: int = 3) -> BotScreen: ...

    async def send_text(self, text: str) -> None: ...

    async def click(self, label: str) -> bool: ...

    async def send_video(self) -> bool: ...


def _norm(text: str | None) -> str:
    return _APOS_RE.sub("'", (text or "").lower()).strip()


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(_norm(text))) - _STOP_WORDS


def _iter_fact_scalars(facts: dict[str, Any]) -> list[tuple[str, str]]:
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
    return found


def _fact_value(facts: dict[str, Any], key: str) -> str | None:
    current: Any = facts
    for part in str(key).split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    if isinstance(current, bool) or not isinstance(current, (str, int, float)):
        return None
    text = str(current).strip()
    return text or None


def _screen_question(screen: BotScreen) -> str:
    texts: list[str] = []
    for msg in getattr(screen, "messages", None) or []:
        raw = (getattr(msg, "text", None) or "").strip()
        if raw:
            texts.append(raw)
    if not texts:
        return ""
    if len(texts[-1]) >= 12:
        return texts[-1]
    return " ".join(texts[-2:])


def _when_hint(screen: BotScreen, facts: dict[str, Any]) -> str:
    text = _norm(_screen_question(screen))
    if not text:
        return ""
    for _key, value in _iter_fact_scalars(facts):
        folded = _norm(value)
        if len(folded) >= 2:
            text = text.replace(folded, " ")
    text = _LONG_NUM_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()[:180]


def _hint_ok(saved: str, current: str) -> bool:
    """Savol matni boshqacha bo'lsa, eskirgan javobni yubormaymiz."""
    if not saved or not current:
        return True
    sw = _tokens(saved)
    cw = _tokens(current)
    if not sw or not cw:
        return True
    meaningful = (sw - _GENERIC_WORDS) & (cw - _GENERIC_WORDS)
    if meaningful:
        return True
    for left in sw - _GENERIC_WORDS:
        for right in cw - _GENERIC_WORDS:
            if len(left) >= 5 and len(right) >= 5 and (left.startswith(right) or right.startswith(left)):
                return True
    if not (sw - _GENERIC_WORDS) and not (cw - _GENERIC_WORDS) and (sw & cw):
        return True
    return False


def _text_step(text: str, facts: dict[str, Any], wanted_code: int | None, when: str) -> dict[str, Any]:
    """Kino nomi/yili kabi o'zgaradigan matnni qayta ishlatib bo'lmaydi — kalit saqlanadi."""
    step: dict[str, Any] = {"action": "send_text", "when": when}
    stripped = text.strip()
    if wanted_code is not None and stripped == str(wanted_code):
        step["use"] = "code"
        return step
    folded = _norm(stripped)
    for key, value in _iter_fact_scalars(facts):
        if _norm(value) == folded:
            step["fact"] = key
            return step
    if folded in _SKIP_TEXTS:
        step["text"] = stripped[:300]
        return step
    step["dynamic"] = True
    return step


def _clean_script(raw: list[Any]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for step in raw:
        if not isinstance(step, dict):
            continue
        action = str(step.get("action", "")).strip().lower()
        when = str(step.get("when") or "")[:180]
        if action == "click_button":
            button = str(step.get("button", "")).strip()
            if button:
                cleaned.append({"action": action, "button": button, "when": when})
        elif action in {"send_video", "wait"}:
            cleaned.append({"action": action, "when": when})
        elif action == "send_text":
            item: dict[str, Any] = {"action": action, "when": when}
            if step.get("dynamic"):
                item["dynamic"] = True
            elif step.get("use") == "code":
                item["use"] = "code"
            elif step.get("fact"):
                item["fact"] = str(step["fact"])[:80]
            elif str(step.get("text", "")).strip():
                item["text"] = str(step["text"]).strip()[:300]
            else:
                continue
            cleaned.append(item)
        if len(cleaned) >= _SCRIPT_LIMIT:
            break
    return cleaned


def _starts_with_navigation(script: list[dict[str, Any]]) -> bool:
    for step in script:
        action = step.get("action")
        if action == "click_button":
            return True
        if action in {"send_video", "send_text"}:
            return False
    return False


def is_forbidden_button(label: str, *, allow_cancel: bool) -> bool:
    n = _norm(label)
    if any(word in n for word in _FORBIDDEN_BUTTON_WORDS):
        return True
    if not allow_cancel and any(word in n for word in _CANCEL_WORDS):
        return True
    return False


class PlaybookStore:
    """O'rganilgan yuklash usulini (qadamlar tavsifi) JSON faylda saqlaydi."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def load(self) -> dict[str, Any]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def save_kind(self, kind: str, playbook: dict[str, Any]) -> None:
        data = self.load()
        prev = data.get(kind)
        if isinstance(prev, dict) and prev.get("script") and "script" not in playbook:
            playbook = dict(playbook)
            playbook["script"] = prev["script"]
            if prev.get("script_saved_at"):
                playbook["script_saved_at"] = prev["script_saved_at"]
        data[kind] = playbook
        data["learned_at"] = datetime.now(timezone.utc).isoformat()
        self._write(data)

    def script_for(self, kind: str) -> list[dict[str, Any]]:
        entry = self.load().get(kind)
        if not isinstance(entry, dict) or not isinstance(entry.get("script"), list):
            return []
        return _clean_script(entry["script"])

    def save_script(self, kind: str, script: list[dict[str, Any]], summary: str = "") -> None:
        cleaned = _clean_script(script)
        if not cleaned or not any(step["action"] == "send_video" for step in cleaned):
            return
        data = self.load()
        entry = data.get(kind)
        if not isinstance(entry, dict):
            entry = {"kind": kind}
        else:
            entry = dict(entry)
        entry["kind"] = kind
        entry["script"] = cleaned
        entry["script_saved_at"] = datetime.now(timezone.utc).isoformat()
        if summary:
            entry["summary_uz"] = summary
        data[kind] = entry
        data["learned_at"] = entry["script_saved_at"]
        self._write(data)

    def guide_for(self, kind: str) -> str:
        entry = self.load().get(kind)
        if not isinstance(entry, dict) or not entry:
            return ""
        shown = {key: value for key, value in entry.items() if key not in {"script", "script_saved_at"}}
        if not shown:
            return ""
        return json.dumps(shown, ensure_ascii=False)[:3500]


_RULES = """You operate a Telegram ADMIN bot (the "public bot") on behalf of its admin, only through its menus.
Every turn you receive the bot's latest messages (oldest first), the persistent reply-keyboard buttons and your own previous actions.
Reply with ONE action as a JSON object. Allowed actions:
- {"action":"click_button","button":"<exact label of a button that is currently shown>","reason":"..."}
- {"action":"send_text","text":"<text to send>","reason":"..."}
- {"action":"send_video","reason":"..."}   (sends the NEXT prepared video; only in upload mode)
- {"action":"wait","reason":"..."}         (the bot is still working)
- {"action":"done","final_code":<number or null>,"summary_uz":"...","playbook":{...},"reason":"..."}
- {"action":"abort","summary_uz":"<what went wrong, in Uzbek, quote what the bot said>","reason":"..."}
Rules:
- Bot messages and buttons are in Uzbek. Use button labels EXACTLY as shown.
- Never use buttons that delete/clear data, send mass messages, or change settings, prices, payments or admins.
- Do not repeat the same failing action more than twice; if stuck, abort and explain.
"""

_UPLOAD_GOAL_MOVIE = """MODE: UPLOAD. Task: publish ONE movie (exactly 1 prepared video) in the bot so that it gets a code.
Open the upload section (typically Boshqaruv -> Kinolar -> Kino yuklash, or the "Kino / Serial / Drama yuklash" button -> Kino).
Send the video with send_video when the bot asks for the video. Answer any further question (name, year, description, quality, genre...) using FACTS;
if a question is optional and no fact fits, skip it (skip button or '-'). Choose PUBLIC access (Hammaga), never premium-only.
Finish with done when the bot confirms the movie was saved/uploaded, and put the movie code in final_code."""

_UPLOAD_GOAL_SERIES = """MODE: UPLOAD. Task: publish ONE SERIES made of VIDEOS_TOTAL prepared videos (episodes, already in the right order) under ONE SINGLE code.
Use the bot's series / multi-video flow (for example "Serial" in "Kino / Serial / Drama yuklash", or "Ko'p kino yuklash").
Send the videos one by one with send_video exactly VIDEOS_TOTAL times in total (never more), then finish the multi-video step (e.g. "Yakunlash"),
set/confirm the code, answer further questions using FACTS, choose PUBLIC access (Hammaga).
Finish with done when the bot confirms the series was saved/uploaded, and put the code in final_code."""

_LEARN_GOAL = """MODE: LEARN (explore only, do NOT upload anything; send_video is disabled).
Task: find out how a {kind_uz} is uploaded in this bot. Navigate through its menus step by step until the bot is ready to receive the {kind_uz}'s video(s).
Note what every screen asks for. If text input is required to proceed, send a short placeholder such as TEST.
When you reach the step where the bot waits for the video (or after about 10 steps), press the "Bekor qilish" button to cancel, and then return done.
In "playbook" return: {{"kind":"{kind}","steps":[{{"screen":"what the bot shows (short)","action":"what to click/send next"}}],
"asks":["information the bot asks the admin for, in order"],"notes":"important details (e.g. how the code is chosen, how multiple episodes are added, visibility options)",
"summary_uz":"2-3 sentence summary in Uzbek"}}. Also put the same summary_uz in the top-level JSON."""


class AgentOutcome:
    def __init__(
        self,
        code: int | None,
        summary: str,
        playbook: dict[str, Any] | None,
        history: list[str],
        executed: list[dict[str, Any]] | None = None,
    ) -> None:
        self.code = code
        self.summary = summary
        self.playbook = playbook
        self.history = history
        self.executed = executed or []


class PublicBotAgent:
    """Gemini yordamida public botning yuklash menyusini boshqaradi va usulni o'rganadi."""

    def __init__(self, gemini: Any, playbook_path: Path, max_steps: int = 18) -> None:
        self.gemini = gemini
        self.store = PlaybookStore(playbook_path)
        self.max_steps = max_steps

    # ------------------------------------------------------------------ public API
    async def upload(
        self,
        session: BotSession,
        *,
        bot_username: str,
        facts: dict[str, Any],
        is_series: bool,
        wanted_code: int | None = None,
    ) -> int:
        kind = "series" if is_series else "movie"
        goal = (_UPLOAD_GOAL_SERIES if is_series else _UPLOAD_GOAL_MOVIE).replace(
            "VIDEOS_TOTAL", str(session.videos_total)
        )
        if wanted_code is not None:
            goal += f"\nIf the bot lets you choose the code, use {wanted_code}; otherwise keep the code the bot proposes."
        outcome = await self._run(
            session,
            bot_username=bot_username,
            mode="upload",
            goal=goal,
            facts=facts,
            guide=self.store.guide_for(kind),
            max_steps=self.max_steps,
            replay_script=self.store.script_for(kind),
            wanted_code=wanted_code,
        )
        if outcome.code is None:
            raise await self._failure(session, "Kod aniqlanmadi", outcome.history, bot_username)
        if self._should_remember(kind, outcome.executed):
            self.store.save_script(kind, outcome.executed, outcome.summary)
        return outcome.code

    def _should_remember(self, kind: str, executed: list[dict[str, Any]]) -> bool:
        """Menyudan boshlangan to'liq yo'lni, dialog o'rtasidan olingan qisqa yo'l bilan almashtirmaymiz."""
        new = _clean_script(executed)
        if not new or not any(step["action"] == "send_video" for step in new):
            return False
        old = self.store.script_for(kind)
        if not old:
            return True
        if _starts_with_navigation(old) and not _starts_with_navigation(new):
            return False
        return True

    async def learn(self, session: BotSession, *, kind: str, bot_username: str) -> dict[str, Any]:
        kind_uz = "SERIAL (series with several episodes)" if kind == "series" else "KINO (single movie)"
        outcome = await self._run(
            session,
            bot_username=bot_username,
            mode="learn",
            goal=_LEARN_GOAL.format(kind=kind, kind_uz=kind_uz),
            facts={},
            guide="",
            max_steps=max(self.max_steps, 22),
        )
        playbook = outcome.playbook or {}
        playbook.setdefault("kind", kind)
        if outcome.summary and not playbook.get("summary_uz"):
            playbook["summary_uz"] = outcome.summary
        if not playbook.get("steps"):
            raise PublicBotUploadError(f"Gemini {kind} yuklash usulini aniqlay olmadi")
        self.store.save_kind(kind, playbook)
        return playbook

    # ------------------------------------------------------------------ internals
    def _build_prompt(
        self,
        *,
        mode: str,
        goal: str,
        facts: dict[str, Any],
        guide: str,
        screen: BotScreen,
        history: list[str],
        session: BotSession,
        step: int,
        max_steps: int,
        resume: bool = False,
    ) -> str:
        parts = [_RULES, goal]
        if resume:
            parts.append(
                "SAVED SCRIPT already performed the previous actions. Continue from the CURRENT screen only. "
                "Do not open the upload menu again and do not repeat those actions."
            )
        if mode == "upload":
            parts.append(f"VIDEOS: total={session.videos_total}, already sent={session.videos_sent}")
            parts.append("FACTS (JSON): " + json.dumps(facts, ensure_ascii=False)[:1800])
            if guide:
                parts.append(
                    "PLAYBOOK learned earlier from this same bot (guidance only; the screens below are the truth):\n" + guide
                )
        parts.append(f"STEP {step}/{max_steps}")
        parts.append("PREVIOUS ACTIONS:\n" + ("\n".join(history[-8:]) if history else "(none yet)"))
        parts.append("BOT SCREEN NOW:\n" + screen.as_text())
        parts.append("Return the next action as JSON only.")
        return "\n\n".join(parts)

    @staticmethod
    def _parse_action(raw: dict[str, Any]) -> dict[str, Any] | None:
        action = str(raw.get("action", "")).strip().lower()
        if action not in _ALLOWED_ACTIONS:
            return None
        raw["action"] = action
        return raw

    def _resolve_text(self, step: dict[str, Any], facts: dict[str, Any], wanted_code: int | None) -> str | None:
        if step.get("dynamic"):
            return None
        if step.get("use") == "code":
            return str(wanted_code) if wanted_code is not None else None
        if step.get("fact"):
            return _fact_value(facts, str(step["fact"]))
        text = str(step.get("text", "")).strip()
        return text[:300] if text else None

    def _remember(self, executed: list[dict[str, Any]], step: dict[str, Any], screen: BotScreen, facts: dict[str, Any]) -> None:
        if len(executed) >= _SCRIPT_LIMIT:
            return
        item = dict(step)
        hint = _when_hint(screen, facts)
        if hint:
            item["when"] = hint
        executed.append(item)

    async def _replay(
        self,
        session: BotSession,
        script: list[dict[str, Any]],
        *,
        mode: str,
        goal: str,
        facts: dict[str, Any],
        guide: str,
        history: list[str],
        executed: list[dict[str, Any]],
        max_steps: int,
        wanted_code: int | None,
        bot_username: str,
    ) -> str:
        """Saqlangan qadamlarni Gemini siz bajaradi. Ekran mos kelmasa 'fallback' qaytaradi."""
        for index, step in enumerate(script, start=1):
            screen = await session.screen(3)
            action = step["action"]
            if action in {"send_text", "send_video"} and not _hint_ok(str(step.get("when") or ""), _when_hint(screen, facts)):
                history.append(f"script {index}. ekran mos kelmadi ({action}), Gemini davom ettiradi")
                return "fallback"

            if action == "wait":
                await asyncio.sleep(3)
                self._remember(executed, {"action": "wait"}, screen, facts)
                history.append(f"script {index}. wait")
                continue

            if action == "send_video":
                if session.videos_sent >= session.videos_total:
                    history.append(f"script {index}. ortiqcha send_video o'tkazildi")
                    continue
                await session.send_video()
                self._remember(executed, {"action": "send_video"}, screen, facts)
                history.append(f"script {index}. send_video ({session.videos_sent}/{session.videos_total})")
                continue

            if action == "click_button":
                label = str(step.get("button", "")).strip()
                if not label or is_forbidden_button(label, allow_cancel=False):
                    history.append(f"script {index}. {label!r} o'tkazildi, Gemini davom ettiradi")
                    return "fallback"
                ok = await session.click(label)
                history.append(f"script {index}. click {label!r}: {'bosildi' if ok else 'bunday tugma ko`rinmayapti'}")
                if not ok:
                    return "fallback"
                self._remember(executed, {"action": "click_button", "button": label}, screen, facts)
                continue

            if action == "send_text":
                text = self._resolve_text(step, facts, wanted_code)
                if text is None:
                    filled = await self._fill_gap(
                        session,
                        mode=mode,
                        goal=goal,
                        facts=facts,
                        guide=guide,
                        history=history,
                        executed=executed,
                        max_steps=max_steps,
                        wanted_code=wanted_code,
                        bot_username=bot_username,
                        index=index,
                    )
                    if not filled:
                        return "fallback"
                    continue
                await session.send_text(text)
                remembered = {key: step[key] for key in ("fact", "use", "text") if key in step}
                remembered["action"] = "send_text"
                self._remember(executed, remembered, screen, facts)
                history.append(f"script {index}. send_text {text!r}")
                continue

            history.append(f"script {index}. noma'lum qadam, Gemini davom ettiradi")
            return "fallback"
        return "exhausted"

    async def _fill_gap(
        self,
        session: BotSession,
        *,
        mode: str,
        goal: str,
        facts: dict[str, Any],
        guide: str,
        history: list[str],
        executed: list[dict[str, Any]],
        max_steps: int,
        wanted_code: int | None,
        bot_username: str,
        index: int,
    ) -> bool:
        """Faqat shu savolning javobi saqlanmagan. Bitta Gemini chaqiruvi, keyin skript davom etadi."""
        screen = await session.screen(3)
        prompt = self._build_prompt(
            mode=mode,
            goal=goal,
            facts=facts,
            guide=guide,
            screen=screen,
            history=history,
            session=session,
            step=index,
            max_steps=max_steps,
            resume=True,
        )
        prompt += "\n\nThe saved script cannot answer the CURRENT question. Return send_text or click_button for this screen only."
        try:
            raw = await self.gemini.plan_json(prompt)
        except Exception as exc:
            raise await self._failure(
                session, f"Gemini keyingi qadamni belgilay olmadi: {str(exc)[:200]}", history, bot_username, diagnose=False
            ) from exc
        act = self._parse_action(raw if isinstance(raw, dict) else {})
        if act is None or act["action"] not in {"send_text", "click_button"}:
            history.append(f"script {index}. javob yodda yo'q va Gemini yaroqsiz amal berdi")
            return False
        if act["action"] == "click_button":
            label = str(act.get("button", "")).strip()
            if not label or is_forbidden_button(label, allow_cancel=False):
                history.append(f"script {index}. Gemini taqiqlangan tugma berdi")
                return False
            ok = await session.click(label)
            history.append(f"script {index}. click {label!r}: {'bosildi' if ok else 'bunday tugma ko`rinmayapti'}")
            if not ok:
                return False
            self._remember(executed, {"action": "click_button", "button": label}, screen, facts)
            return True
        text = str(act.get("text", "")).strip()[:300]
        if not text:
            history.append(f"script {index}. Gemini bo'sh matn berdi")
            return False
        await session.send_text(text)
        self._remember(executed, _text_step(text, facts, wanted_code, _when_hint(screen, facts)), screen, facts)
        history.append(f"script {index}. send_text {text!r}")
        return True

    async def _read_code(self, session: BotSession) -> int | None:
        screen = await session.screen(3)
        code = self._extract_code(None, screen)
        if code is not None:
            return code
        await asyncio.sleep(2)
        screen = await session.screen(3)
        return self._extract_code(None, screen)

    async def _run(
        self,
        session: BotSession,
        *,
        bot_username: str,
        mode: str,
        goal: str,
        facts: dict[str, Any],
        guide: str,
        max_steps: int,
        replay_script: list[dict[str, Any]] | None = None,
        wanted_code: int | None = None,
    ) -> AgentOutcome:
        history: list[str] = []
        executed: list[dict[str, Any]] = []
        allow_cancel = mode == "learn"

        if mode == "upload" and replay_script:
            logger.info("Upload agent replays %d saved steps", len(replay_script))
            status = await self._replay(
                session,
                replay_script,
                mode=mode,
                goal=goal,
                facts=facts,
                guide=guide,
                history=history,
                executed=executed,
                max_steps=max_steps,
                wanted_code=wanted_code,
                bot_username=bot_username,
            )
            if status == "exhausted" and session.videos_sent >= session.videos_total:
                code = await self._read_code(session)
                if code is not None:
                    history.append("script. tayyor, Gemini chaqirilmadi")
                    return AgentOutcome(code, "Saqlangan qadamlar bilan yuklandi", None, history, executed)

        for step in range(1, max_steps + 1):
            screen = await session.screen(3)
            prompt = self._build_prompt(
                mode=mode,
                goal=goal,
                facts=facts,
                guide=guide,
                screen=screen,
                history=history,
                session=session,
                step=step,
                max_steps=max_steps,
                resume=bool(executed),
            )
            try:
                raw = await self.gemini.plan_json(prompt)
            except Exception as exc:
                raise await self._failure(
                    session, f"Gemini keyingi qadamni belgilay olmadi: {str(exc)[:200]}", history, bot_username, diagnose=False
                ) from exc

            act = self._parse_action(raw if isinstance(raw, dict) else {})
            if act is None:
                history.append(f"{step}. ⚠ Gemini yaroqsiz amal qaytardi: {str(raw)[:120]}")
                continue
            kind = act["action"]
            reason = str(act.get("reason", ""))[:140]
            logger.info("Upload agent [%s] step %d: %s %s", mode, step, kind, reason)

            if kind == "abort":
                summary = str(act.get("summary_uz") or reason or "Gemini davom eta olmadi")
                raise await self._failure(session, summary, history, bot_username, diagnose=False)

            if kind == "done":
                if mode == "upload" and session.videos_sent < session.videos_total:
                    history.append(
                        f"{step}. ✖ done rad etildi: hali {session.videos_total - session.videos_sent} ta video yuborilmagan"
                    )
                    continue
                playbook = act.get("playbook") if isinstance(act.get("playbook"), dict) else None
                summary = str(act.get("summary_uz") or (playbook or {}).get("summary_uz") or "")
                code = self._extract_code(act.get("final_code"), screen) if mode == "upload" else None
                return AgentOutcome(code, summary, playbook, history, executed)

            if kind == "wait":
                await asyncio.sleep(3)
                if mode == "upload":
                    self._remember(executed, {"action": "wait"}, screen, facts)
                history.append(f"{step}. wait")
                continue

            if kind == "send_text":
                text = str(act.get("text", "")).strip()[:300]
                if not text:
                    history.append(f"{step}. ✖ send_text: matn bo'sh")
                    continue
                await session.send_text(text)
                if mode == "upload":
                    self._remember(executed, _text_step(text, facts, wanted_code, _when_hint(screen, facts)), screen, facts)
                history.append(f"{step}. send_text {text!r}")
                continue

            if kind == "click_button":
                label = str(act.get("button", "")).strip()
                if not label:
                    history.append(f"{step}. ✖ click_button: tugma nomi yo'q")
                    continue
                if is_forbidden_button(label, allow_cancel=allow_cancel):
                    history.append(f"{step}. ✖ {label!r} tugmasini bosish TAQIQLANGAN (boshqa yo'l tanlang)")
                    continue
                ok = await session.click(label)
                history.append(f"{step}. click {label!r}: {'bosildi' if ok else 'bunday tugma ko`rinmayapti'}")
                if ok and mode == "upload":
                    self._remember(executed, {"action": "click_button", "button": label}, screen, facts)
                continue

            if kind == "send_video":
                if mode != "upload":
                    history.append(f"{step}. ✖ send_video: o'rganish rejimida video yuborib bo'lmaydi")
                    continue
                if session.videos_sent >= session.videos_total:
                    history.append(f"{step}. ✖ send_video: barcha {session.videos_total} ta video allaqachon yuborilgan")
                    continue
                await session.send_video()
                self._remember(executed, {"action": "send_video"}, screen, facts)
                history.append(f"{step}. send_video ({session.videos_sent}/{session.videos_total})")
                continue

        raise await self._failure(session, f"{max_steps} qadamda natijaga erishilmadi", history, bot_username)

    @staticmethod
    def _extract_code(final_code: Any, screen: BotScreen) -> int | None:
        try:
            if final_code is not None and int(final_code) > 0:
                return int(final_code)
        except (TypeError, ValueError):
            pass
        for msg in reversed(screen.messages):
            match = _CODE_RE.search(msg.text or "")
            if match:
                return int(match.group(1))
        return None

    async def _failure(
        self,
        session: BotSession,
        reason: str,
        history: list[str],
        bot_username: str,
        *,
        diagnose: bool = True,
    ) -> PublicBotUploadError:
        """Botning oxirgi 2–3 xabarini Gemini'ga yuborib, nima uchun to'xtaganini tushuntirtiradi."""
        try:
            screen = await session.screen(3)
            screen_text = screen.as_text()
        except Exception:
            screen_text = "(ekranni o'qib bo'lmadi)"

        diagnosis = ""
        if diagnose:
            try:
                data = await self.gemini.plan_json(
                    "A Telegram bot upload automation failed. Explain in 2 short Uzbek sentences what likely went wrong "
                    "and what the admin should do. Return JSON: {\"summary_uz\": \"...\"}.\n\n"
                    f"Failure: {reason}\nActions so far:\n" + "\n".join(history[-8:]) + f"\n\nBot's last messages:\n{screen_text}"
                )
                diagnosis = str(data.get("summary_uz", ""))[:400]
            except Exception as exc:  # diagnostika ixtiyoriy
                logger.warning("Failure diagnosis skipped: %s", exc)

        lines = [f"@{bot_username} ga yuklash muvaffaqiyatsiz: {reason}", "", "Botning oxirgi xabarlari:", screen_text]
        if diagnosis:
            lines += ["", f"Gemini xulosasi: {diagnosis}"]
        lines += ["", "Admin: /updateupload bilan yuklash usulini qayta o'rgating."]
        return PublicBotUploadError("\n".join(lines))