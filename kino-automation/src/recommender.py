from __future__ import annotations

import asyncio
import html
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from src.matching import display_site_title
from src.recommender_store import RecommenderStore

logger = logging.getLogger(__name__)

NotifyAdmins = Callable[[str, list], Awaitable[None]]

# ── Zaxira savollar (Gemini ishlamasa) ─────────────────────────────
FALLBACK_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "type",
        "text": "Nima ko‘rmoqchisiz?",
        "multi": False,
        "options": [
            {"id": "movie", "label": "🎬 Film"},
            {"id": "series", "label": "📺 Serial"},
            {"id": "any", "label": "🔄 Farqi yo‘q"},
        ],
    },
    {
        "id": "genre",
        "text": "Qaysi janr(lar) yoqadi?",
        "multi": True,
        "options": [
            {"id": "jangari", "label": "Jangari"},
            {"id": "komediya", "label": "Komediya"},
            {"id": "drama", "label": "Drama"},
            {"id": "triller", "label": "Triller"},
            {"id": "fantastika", "label": "Fantastika"},
            {"id": "qo'rqinchli", "label": "Qo‘rqinchli"},
            {"id": "romantika", "label": "Romantika"},
            {"id": "detektiv", "label": "Detektiv"},
        ],
    },
    {
        "id": "mood",
        "text": "Kayfiyatingiz qanday?",
        "multi": False,
        "options": [
            {"id": "yengil", "label": "😊 Yengil / kulgili"},
            {"id": "jiddiiy", "label": "😐 Jiddiy"},
            {"id": "hayajon", "label": "🔥 Hayajonli"},
            {"id": "qorongu", "label": "🌑 Qorong‘u"},
            {"id": "any", "label": "🔄 Farqi yo‘q"},
        ],
    },
    {
        "id": "era",
        "text": "Qaysi yillar?",
        "multi": False,
        "options": [
            {"id": "new", "label": "2020+"},
            {"id": "2010s", "label": "2010–2019"},
            {"id": "2000s", "label": "2000–2009"},
            {"id": "old", "label": "2000 dan oldin"},
            {"id": "any", "label": "🔄 Farqi yo‘q"},
        ],
    },
    {
        "id": "length",
        "text": "Davomiylik?",
        "multi": False,
        "options": [
            {"id": "short", "label": "⏱ Qisqa (<100 daq)"},
            {"id": "medium", "label": "⏱ O‘rtacha"},
            {"id": "long", "label": "⏱ Uzoq"},
            {"id": "any", "label": "🔄 Farqi yo‘q"},
        ],
    },
]

GENRE_KW: dict[str, list[str]] = {
    "jangari": ["jangari", "action", "jangi", "urush", "martial"],
    "komediya": ["komediya", "comedy", "kulgi", "hajviy"],
    "drama": ["drama", "dram"],
    "triller": ["triller", "thriller", "suspense"],
    "fantastika": ["fantastika", "sci-fi", "science fiction", "fantaziya", "fantasy"],
    "qo'rqinchli": ["qo'rqinchli", "horror", "qorqinchli", "daxshat"],
    "romantika": ["romantika", "romance", "muhabbat", "ishq"],
    "detektiv": ["detektiv", "detective", "crime", "jinoyat", "sirli"],
}

MOOD_GENRES: dict[str, list[str]] = {
    "yengil": ["komediya", "romantika"],
    "jiddiiy": ["drama", "detektiv"],
    "hayajon": ["jangari", "triller", "fantastika"],
    "qorongu": ["triller", "qo'rqinchli", "drama"],
}

ERA_RANGES: dict[str, tuple[int, int]] = {
    "new": (2020, 2030),
    "2010s": (2010, 2019),
    "2000s": (2000, 2009),
    "old": (1900, 1999),
}


@dataclass
class Profile:
    media_type: str = "any"  # movie | series | any
    genres: list[str] = field(default_factory=list)
    mood: str = "any"
    era: str = "any"
    length: str = "any"
    raw_answers: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "media_type": self.media_type,
            "genres": self.genres,
            "mood": self.mood,
            "era": self.era,
            "length": self.length,
            "raw_answers": self.raw_answers,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "Profile":
        if not data:
            return cls()
        return cls(
            media_type=str(data.get("media_type") or "any"),
            genres=list(data.get("genres") or []),
            mood=str(data.get("mood") or "any"),
            era=str(data.get("era") or "any"),
            length=str(data.get("length") or "any"),
            raw_answers=dict(data.get("raw_answers") or {}),
        )


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower().strip())


def score_item(item: dict[str, Any], profile: Profile) -> float:
    """0..100 ball."""
    score = 0.0
    genres_txt = _norm(str(item.get("genres") or ""))
    desc = _norm(str(item.get("description") or ""))
    tags = _norm(str(item.get("tags") or ""))
    blob = f"{genres_txt} {desc} {tags} {_norm(str(item.get('title') or ''))}"
    year = item.get("year")
    try:
        year_i = int(year) if year is not None else None
    except (TypeError, ValueError):
        year_i = None
    runtime = item.get("runtime_min")
    try:
        runtime_i = int(runtime) if runtime is not None else None
    except (TypeError, ValueError):
        runtime_i = None

    # Janr
    if profile.genres:
        hits = 0
        for g in profile.genres:
            kws = GENRE_KW.get(g, [g])
            if any(k in blob for k in kws):
                hits += 1
        score += 35.0 * (hits / max(1, len(profile.genres)))
    else:
        score += 10.0

    # Kayfiyat → janr
    if profile.mood and profile.mood != "any":
        mood_gs = MOOD_GENRES.get(profile.mood, [])
        if any(any(k in blob for k in GENRE_KW.get(g, [g])) for g in mood_gs):
            score += 20.0
        else:
            score += 5.0
    else:
        score += 8.0

    # Yil
    if profile.era and profile.era != "any" and year_i:
        lo, hi = ERA_RANGES.get(profile.era, (0, 9999))
        if lo <= year_i <= hi:
            score += 20.0
        elif abs(year_i - (lo + hi) // 2) <= 5:
            score += 10.0
    else:
        score += 8.0

    # Davomiylik
    if profile.length and profile.length != "any" and runtime_i:
        if profile.length == "short" and runtime_i < 100:
            score += 15.0
        elif profile.length == "medium" and 90 <= runtime_i <= 140:
            score += 15.0
        elif profile.length == "long" and runtime_i > 130:
            score += 15.0
        else:
            score += 4.0
    else:
        score += 6.0

    # Meta to‘liqligi bonus
    if genres_txt:
        score += 5.0
    if desc:
        score += 3.0

    return min(100.0, score)


class RecommenderService:
    def __init__(
        self,
        *,
        settings: Any,
        pipeline: Any,
        store: RecommenderStore,
        notify_admins: NotifyAdmins,
    ) -> None:
        self.settings = settings
        self.pipeline = pipeline
        self.store = store
        self.notify_admins = notify_admins

    @property
    def _gemini(self) -> Any:
        return self.pipeline.gemini

    @property
    def max_questions(self) -> int:
        return int(getattr(self.settings, "recommend_max_questions", 8) or 8)

    @property
    def results_n(self) -> int:
        return int(getattr(self.settings, "recommend_results", 3) or 3)

    @property
    def daily_limit(self) -> int:
        return int(getattr(self.settings, "recommend_daily_limit", 5) or 5)

    @property
    def ai_questions(self) -> bool:
        return bool(getattr(self.settings, "recommend_ai_questions", True))

    async def _plan(self, prompt: str, timeout: float = 60.0) -> dict[str, Any] | None:
        try:
            return await asyncio.wait_for(self._gemini.plan_json(prompt), timeout=timeout)
        except Exception as exc:
            logger.warning("Recommender Gemini: %s", str(exc)[:160])
            return None

    # ── Enrich (BOSQICH 1) ─────────────────────────────────────────
    async def enrich(
        self,
        *,
        batches: int = 5,
        batch_size: int = 10,
        progress: Callable[[int, int], Awaitable[None]] | None = None,
    ) -> tuple[int, int]:
        done = 0
        for _ in range(batches):
            rows = await self.store.load_catalog(only_missing_meta=True, limit=batch_size)
            if not rows:
                break
            listing = "\n".join(
                f"{r['code']} | {display_site_title(str(r['title']))[:90]} | {r.get('year') or '?'}"
                for r in rows
            )
            prompt = (
                "For each movie/series below (code | title | year) return metadata. "
                "Use only what you actually know; leave a field empty ('' or null) if unsure. Never invent.\n"
                'JSON: {"items":[{"code":"...","genres_uz":"Jangari, Triller","country_uz":"AQSH",'
                '"director":"","cast":["",""],"year":2016,"runtime_min":118,'
                '"description_uz":"1-2 gap, spoylersiz, o\'zbekcha"}]}\n\n'
                + listing
            )
            data = await self._plan(prompt, timeout=90.0)
            returned = {
                str(i.get("code")): i
                for i in (data or {}).get("items", [])
                if isinstance(i, dict)
            }
            for row in rows:
                code = str(row["code"])
                item = returned.get(code)
                if item:
                    cast = item.get("cast") or []
                    runtime = item.get("runtime_min")
                    year = item.get("year")
                    await self.store.save_meta(
                        code,
                        genres=str(item.get("genres_uz") or ""),
                        country=str(item.get("country_uz") or ""),
                        director=str(item.get("director") or ""),
                        cast_text=(
                            ", ".join(str(c) for c in cast if c)[:300]
                            if isinstance(cast, list)
                            else ""
                        ),
                        description=str(item.get("description_uz") or "")[:600],
                        runtime_min=runtime if isinstance(runtime, int) else None,
                        year=year if isinstance(year, int) else None,
                        tags=(
                            ""
                            if item.get("genres_uz") or item.get("description_uz")
                            else "enrich_tried"
                        ),
                    )
                    done += 1
                else:
                    await self.store.save_meta(code, tags="enrich_tried")
            remaining = len(await self.store.load_catalog(only_missing_meta=True))
            if progress:
                await progress(done, remaining)
            if data is None:
                break
        remaining = len(await self.store.load_catalog(only_missing_meta=True))
        return done, remaining

    # ── Sessiya ────────────────────────────────────────────────────
    async def start_session(self, user_id: int) -> tuple[bool, str, dict[str, Any] | None]:
        """(ok, message_html, session_dict_or_none)."""
        if not getattr(self.settings, "recommend_enabled", True):
            return False, "⚠️ Tavsiya hozir o‘chirilgan.", None

        used = await self.store.get_daily_usage(user_id)
        if used >= self.daily_limit:
            return (
                False,
                f"⏳ Kunlik limit ({self.daily_limit} ta) tugadi. Ertaga qayta urinib ko‘ring.",
                None,
            )

        await self.store.bump_daily_usage(user_id)
        session = await self.store.create_session(user_id)
        return True, "", session

    def build_question_keyboard(
        self,
        question: dict[str, Any],
        selected: set[str],
        *,
        q_index: int,
        total: int,
    ) -> InlineKeyboardMarkup:
        multi = bool(question.get("multi"))
        rows: list[list[InlineKeyboardButton]] = []
        for opt in question.get("options") or []:
            oid = str(opt["id"])
            label = str(opt["label"])
            if multi:
                mark = "☑️" if oid in selected else "⬜"
            else:
                mark = "🔘" if oid in selected else "⚪"
            rows.append(
                [
                    InlineKeyboardButton(
                        text=f"{mark} {label}",
                        callback_data=f"rec:ans:{q_index}:{oid}",
                    )
                ]
            )
        nav: list[InlineKeyboardButton] = []
        if multi:
            nav.append(
                InlineKeyboardButton(
                    text="Davom etish ▶️",
                    callback_data=f"rec:next:{q_index}",
                )
            )
        nav.append(
            InlineKeyboardButton(text="❌ Bekor", callback_data="rec:cancel")
        )
        rows.append(nav)
        if q_index >= 2:
            rows.append(
                [
                    InlineKeyboardButton(
                        text="🎯 Natijani ko‘rsat",
                        callback_data="rec:finish",
                    )
                ]
            )
        return InlineKeyboardMarkup(inline_keyboard=rows)

    def format_question_text(
        self,
        question: dict[str, Any],
        *,
        q_index: int,
        total: int,
    ) -> str:
        multi_note = "\n<i>Bir nechtasini tanlash mumkin</i>" if question.get("multi") else ""
        return (
            f"🎯 <b>Kino tavsiya</b> · {q_index + 1}/{total}\n\n"
            f"{html.escape(str(question.get('text') or ''))}"
            f"{multi_note}"
        )

    def get_fallback_questions(self) -> list[dict[str, Any]]:
        return list(FALLBACK_QUESTIONS)

    async def get_questions_for_session(self, session: dict[str, Any]) -> list[dict[str, Any]]:
        """Sessiya savollari: saqlangan yoki zaxira."""
        saved = session.get("questions")
        if isinstance(saved, list) and saved:
            return saved
        questions = self.get_fallback_questions()[: self.max_questions]
        return questions

    def apply_answer(
        self,
        profile: Profile,
        question: dict[str, Any],
        selected: list[str],
    ) -> Profile:
        qid = str(question.get("id") or "")
        profile.raw_answers[qid] = selected
        if qid == "type" and selected:
            profile.media_type = selected[0]
        elif qid == "genre":
            profile.genres = list(selected)
        elif qid == "mood" and selected:
            profile.mood = selected[0]
        elif qid == "era" and selected:
            profile.era = selected[0]
        elif qid == "length" and selected:
            profile.length = selected[0]
        return profile

    async def rank_catalog(
        self,
        profile: Profile,
        *,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        limit = limit or self.results_n
        catalog = await self.store.load_catalog(only_missing_meta=False, limit=500)
        scored: list[tuple[float, dict[str, Any]]] = []
        for item in catalog:
            # media type filter (title heuristic)
            title = _norm(str(item.get("title") or ""))
            is_series = any(x in title for x in ("serial", "fasl", "season", "qism"))
            if profile.media_type == "movie" and is_series:
                continue
            if profile.media_type == "series" and not is_series:
                # yumshoq: o‘tkazib yubormaymiz, lekin ball past
                pass
            sc = score_item(item, profile)
            if profile.media_type == "series" and is_series:
                sc += 8.0
            if profile.media_type == "movie" and not is_series:
                sc += 5.0
            scored.append((sc, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        out: list[dict[str, Any]] = []
        for sc, item in scored[: max(limit * 3, 10)]:
            row = dict(item)
            row["_score"] = round(sc, 1)
            out.append(row)
        # Gemini qayta tartiblash (ixtiyoriy)
        if self.ai_questions and out:
            picked = await self._gemini_pick(profile, out[:12], limit)
            if picked:
                return picked
        return out[:limit]

    async def _gemini_pick(
        self,
        profile: Profile,
        candidates: list[dict[str, Any]],
        limit: int,
    ) -> list[dict[str, Any]] | None:
        listing = "\n".join(
            f"{c.get('code')} | {display_site_title(str(c.get('title') or ''))[:80]} | "
            f"y={c.get('year') or '?'} | g={str(c.get('genres') or '')[:40]} | score={c.get('_score')}"
            for c in candidates
        )
        prompt = (
            "User profile (Uzbek movie bot):\n"
            f"- type: {profile.media_type}\n"
            f"- genres: {', '.join(profile.genres) or 'any'}\n"
            f"- mood: {profile.mood}\n"
            f"- era: {profile.era}\n"
            f"- length: {profile.length}\n\n"
            f"Pick top {limit} codes that best match. Only from the list.\n"
            'JSON: {"codes":["1032","1040"]}\n\n'
            + listing
        )
        data = await self._plan(prompt, timeout=45.0)
        if not data:
            return None
        codes = [str(c) for c in (data.get("codes") or []) if c]
        if not codes:
            return None
        by_code = {str(c.get("code")): c for c in candidates}
        result = [by_code[c] for c in codes if c in by_code]
        return result[:limit] if result else None

    def format_results(
        self,
        items: list[dict[str, Any]],
        bot_username: str,
    ) -> tuple[str, InlineKeyboardMarkup | None]:
        if not items:
            text = (
                "😔 Didga mos kino bazadan topilmadi.\n"
                "Adminlarga so‘rov yuborish uchun pastdagi tugmani bosing."
            )
            kb = InlineKeyboardMarkup(
                inline_keyboard=[
                    [
                        InlineKeyboardButton(
                            text="📩 Adminga so‘rov",
                            callback_data="rec:request",
                        )
                    ],
                    [
                        InlineKeyboardButton(
                            text="🔄 Qayta boshlash",
                            callback_data="rec:restart",
                        )
                    ],
                ]
            )
            return text, kb

        lines = ["🎯 <b>Sizga mos kinolar:</b>\n"]
        rows: list[list[InlineKeyboardButton]] = []
        for i, it in enumerate(items, 1):
            title = display_site_title(str(it.get("title") or "Noma’lum"))
            code = str(it.get("code") or "")
            year = it.get("year") or ""
            genres = str(it.get("genres") or "")[:40]
            year_s = f" ({year})" if year else ""
            g_s = f"\n   <i>{html.escape(genres)}</i>" if genres else ""
            lines.append(
                f"{i}. <b>{html.escape(title)}</b>{year_s}\n"
                f"   🔢 Kod: <code>{html.escape(code)}</code>{g_s}"
            )
            rows.append(
                [
                    InlineKeyboardButton(
                        text=f"🎬 {title[:28]}",
                        callback_data=f"movie:{code}",
                    )
                ]
            )
        rows.append(
            [
                InlineKeyboardButton(
                    text="🔄 Yana tavsiya",
                    callback_data="rec:restart",
                )
            ]
        )
        lines.append(
            f"\nKodni yozing yoki tugmani bosing · @{html.escape(bot_username)}"
        )
        return "\n".join(lines), InlineKeyboardMarkup(inline_keyboard=rows)

    async def create_admin_request(
        self,
        user_id: int,
        profile: Profile,
        note: str = "",
    ) -> int:
        req_id = await self.store.add_movie_request(
            user_id=user_id,
            profile_json=profile.to_dict(),
            note=note,
        )
        summary = (
            f"📩 <b>Yangi kino so‘rovi</b> #{req_id}\n"
            f"👤 User: <code>{user_id}</code>\n"
            f"🎬 Tur: {html.escape(profile.media_type)}\n"
            f"🏷 Janr: {html.escape(', '.join(profile.genres) or '—')}\n"
            f"😊 Kayfiyat: {html.escape(profile.mood)}\n"
            f"📅 Davr: {html.escape(profile.era)}\n"
        )
        if note:
            summary += f"📝 {html.escape(note[:200])}\n"
        try:
            await self.notify_admins(summary, [])
        except Exception as exc:
            logger.warning("notify_admins failed: %s", exc)
        return req_id