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

_ALLOWED_ACTIONS = {"click_button", "send_text", "send_video", "wait", "done", "abort"}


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

    def save_kind(self, kind: str, playbook: dict[str, Any]) -> None:
        data = self.load()
        data[kind] = playbook
        data["learned_at"] = datetime.now(timezone.utc).isoformat()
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

    def guide_for(self, kind: str) -> str:
        entry = self.load().get(kind)
        if not entry:
            return ""
        return json.dumps(entry, ensure_ascii=False)[:3500]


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
    def __init__(self, code: int | None, summary: str, playbook: dict[str, Any] | None, history: list[str]) -> None:
        self.code = code
        self.summary = summary
        self.playbook = playbook
        self.history = history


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
        )
        if outcome.code is None:
            raise await self._failure(session, "Kod aniqlanmadi", outcome.history, bot_username)
        return outcome.code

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
    ) -> str:
        parts = [_RULES, goal]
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
    ) -> AgentOutcome:
        history: list[str] = []
        allow_cancel = mode == "learn"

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
            )
            try:
                raw = await self.gemini.plan_json(prompt)
            except Exception as exc:
                raise await self._failure(
                    session, f"Gemini keyingi qadamni belgilay olmadi: {str(exc)[:200]}", history, bot_username, diagnose=False
                ) from exc

            act = self._parse_action(raw)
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
                return AgentOutcome(code, summary, playbook, history)

            if kind == "wait":
                await asyncio.sleep(3)
                history.append(f"{step}. wait")
                continue

            if kind == "send_text":
                text = str(act.get("text", "")).strip()[:300]
                if not text:
                    history.append(f"{step}. ✖ send_text: matn bo'sh")
                    continue
                await session.send_text(text)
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
                continue

            if kind == "send_video":
                if mode != "upload":
                    history.append(f"{step}. ✖ send_video: o'rganish rejimida video yuborib bo'lmaydi")
                    continue
                if session.videos_sent >= session.videos_total:
                    history.append(f"{step}. ✖ send_video: barcha {session.videos_total} ta video allaqachon yuborilgan")
                    continue
                await session.send_video()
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