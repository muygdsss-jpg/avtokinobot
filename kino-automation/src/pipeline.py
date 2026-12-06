from __future__ import annotations

import html
import json
import logging
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aiogram import Bot
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from src.asilmedia_client import AsilmediaClient, AsilmediaMovieDetails, AsilmediaSearchResult
from src.config import Settings
from src.db import Database, JobRecord, MovieRecord
from src.gemini_analyzer import GeminiVideoAnalyzer, MovieIdentification
from src.matching import result_similarity
from src.userbot_client import UserbotPool, UserbotService
from src.web_search import find_uzbek_movie_link

logger = logging.getLogger(__name__)

MAX_BOT_API_DOWNLOAD_BYTES = 19 * 1024 * 1024  # Bot API getFile limit is 20MB

_OPT_QUALITY_RE = re.compile(r"\b(2160|1440|1080|720|480|360)\s*p?\b", re.IGNORECASE)
_OPT_SEASON_RE = re.compile(r"\b(\d+)\s*[-]?\s*(?:fasl|mavsum|sezon|season)\b", re.IGNORECASE)
_OPT_EP_RANGE_RE = re.compile(r"\b(\d+)\s*[-–]\s*(\d+)\s*(?:qism|seriya|ep)?\b", re.IGNORECASE)
_OPT_EP_SINGLE_RE = re.compile(r"\b(\d+)\s*[-]?\s*(?:qism|seriya|epizod|episode|ep)\b", re.IGNORECASE)


@dataclass
class DownloadOptions:
    """Parsed season, episode range, and quality options."""

    season: int = 1
    episode_start: int = 1
    episode_end: int = 1
    quality: str = "720p"


def parse_download_options(text: str, default_quality: str = "720p") -> DownloadOptions:
    """Parse admin input like '2-fasl 1-5 qism 1080p', '3-qism', or '480p'."""
    opts = DownloadOptions(quality=default_quality)

    q_match = _OPT_QUALITY_RE.search(text)
    if q_match:
        opts.quality = f"{q_match.group(1)}p"

    s_match = _OPT_SEASON_RE.search(text)
    if s_match:
        opts.season = max(1, int(s_match.group(1)))

    cleaned = _OPT_QUALITY_RE.sub(" ", text)
    cleaned = _OPT_SEASON_RE.sub(" ", cleaned)

    r_match = _OPT_EP_RANGE_RE.search(cleaned)
    if r_match:
        start_n = max(1, int(r_match.group(1)))
        end_n = max(start_n, int(r_match.group(2)))
        opts.episode_start = start_n
        opts.episode_end = min(end_n, start_n + 24)
        return opts

    ep_match = _OPT_EP_SINGLE_RE.search(cleaned)
    if ep_match:
        ep_n = max(1, int(ep_match.group(1)))
        opts.episode_start = ep_n
        opts.episode_end = ep_n
    return opts


def _safe_title(identification: MovieIdentification) -> str:
    base = identification.title_uz or identification.title_en or identification.title_ru or "Noma'lum kino"
    if (
        identification.title_uz
        and identification.title_en
        and identification.title_uz.lower() != identification.title_en.lower()
    ):
        base = f"{identification.title_uz} / {identification.title_en}"
    if identification.year:
        return f"{base} ({identification.year})"
    return base


def _truncate_plain(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def is_unavailable_error(exc: BaseException) -> bool:
    """@asilmediabot kinoni bermagan (video yubormagan / 'kino topilmadi') holatini aniqlaydi."""
    msg = str(exc).lower()
    return "yubormadi" in msg or "oxirgi javob" in msg


def rank_results(
    identification: MovieIdentification,
    results: list[AsilmediaSearchResult],
) -> list[AsilmediaSearchResult]:
    """Har bir natijaning `score` maydonini 0..1 o'xshashlikka almashtirib, eng o'xshashini birinchi qo'yadi."""
    names = [identification.title_uz or "", identification.title_en or "", identification.title_ru or ""]
    for item in results:
        item.score = result_similarity(names, identification.year, item.title, item.year)
    return sorted(results, key=lambda item: item.score, reverse=True)


def _asilmedia_payload(
    queries: list[str],
    results: list[AsilmediaSearchResult],
    fallback_url: str | None = None,
) -> dict[str, Any]:
    return {
        "fallback_url": fallback_url,
        "queries": queries,
        "results": [
            {
                "movie_id": r.movie_id,
                "title": r.title,
                "url": r.url,
                "year": r.year,
                "score": r.score,
            }
            for r in results
        ],
    }


def build_channel_caption(
    title: str,
    description_uz: str,
    movie_code: str | None,
    bot_username: str,
    max_length: int = 1024,
) -> str:
    """Format the channel post caption without ever slicing HTML tags."""
    footer_lines: list[str] = []
    if movie_code:
        footer_lines.append("")
        footer_lines.append(f"🔢 Kino kodi: <code>{movie_code}</code>")
        footer_lines.append(f"📥 Tomosha qilish: @{html.escape(bot_username)}")
    footer = "\n".join(footer_lines)

    safe_title = f"🎬 <b>{html.escape(_truncate_plain(title, 200))}</b>"
    if not description_uz.strip():
        return f"{safe_title}{footer}"

    overhead = len(safe_title) + 2 + len(footer)
    available_desc = max(40, max_length - overhead - 40)
    safe_desc = html.escape(_truncate_plain(description_uz, available_desc))
    return f"{safe_title}\n\n{safe_desc}{footer}"


def build_channel_keyboard(movie_code: str, bot_username: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="🎬 Tomosha qilish",
                    url=f"https://t.me/{bot_username}?start={movie_code}",
                )
            ]
        ]
    )


def build_group_info_text(
    identification: MovieIdentification,
    footer: str = "⏳ Tez orada yuklab beriladi.",
) -> str:
    """Guruhga yuboriladigan kino haqidagi ma'lumot kartochkasi (admin tasdiqlashidan oldin)."""
    lines = [
        "✅ <b>Kino nomi topildi!</b>",
        "",
        f"🎬 <b>{html.escape(_safe_title(identification))}</b>",
    ]
    if identification.is_series:
        parts = ["Serial"]
        if identification.season:
            parts.append(f"{identification.season}-fasl")
        if identification.episode:
            parts.append(f"{identification.episode}-qism")
        lines.append(f"📺 {html.escape(', '.join(parts))}")
    if identification.genre_uz.strip():
        lines.append(f"🎭 <b>Janr:</b> {html.escape(identification.genre_uz.strip())}")
    if identification.country_uz.strip():
        lines.append(f"🌍 <b>Davlat:</b> {html.escape(identification.country_uz.strip())}")
    if identification.director.strip():
        lines.append(f"🎞 <b>Rejissyor:</b> {html.escape(identification.director.strip())}")
    cast = [c.strip() for c in identification.main_cast if c and c.strip()][:4]
    if cast:
        lines.append(f"👥 <b>Aktyorlar:</b> {html.escape(', '.join(cast))}")
    if identification.description_uz.strip():
        lines.append("")
        lines.append(f"📝 {html.escape(_truncate_plain(identification.description_uz, 600))}")
    lines.append("")
    lines.append(footer)
    return "\n".join(lines)


def build_admin_review_text(
    job_id: int,
    identification: MovieIdentification,
    results: list[AsilmediaSearchResult],
    search_url: str,
    next_code: int | None = None,
    fallback_url: str | None = None,
    note: str | None = None,
) -> str:
    title = _safe_title(identification)
    conf_emoji = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(identification.confidence, "⚪")
    lines = [
        f"🎥 <b>Kino tasdiqlash (#{job_id})</b>",
        "",
        f"🎬 <b>Kino:</b> {html.escape(title)}",
        f"{conf_emoji} <b>Ishonchlilik:</b> {identification.confidence}",
    ]
    if note:
        lines.append(html.escape(note))
    if next_code is not None:
        lines.append(f"🔢 <b>Navbatdagi kod:</b> <code>{next_code}</code>")
    if identification.is_series:
        s_str = f"{identification.season or 1}-fasl"
        e_str = f"{identification.episode or 1}-qism"
        lines.append(f"📺 <b>Tur:</b> Serial ({s_str}, {e_str})")
    if identification.reasoning_uz:
        lines.append(f"💡 <b>Sabab:</b> {html.escape(identification.reasoning_uz)}")
    if identification.description_uz:
        lines.append(f"📝 <b>Tavsif:</b> {html.escape(identification.description_uz)}")

    lines.append("")
    if results:
        lines.append("🔎 <b>Topilgan kinolar (yuklash uchun tugmani bosing):</b>")
        for idx, item in enumerate(results, start=1):
            pct = f" — {int(item.score * 100)}% mos" if 0.0 <= item.score <= 1.0 else ""
            lines.append(f"{idx}. {html.escape(_truncate_plain(item.title, 90))}{pct}")
    else:
        lines.append("⚠️ Saytda avtomatik natija topilmadi. «🤖 Botdan nom bilan» tugmasini bosib ko'ring.")
        if fallback_url:
            lines.append(f"🌐 <b>O'zbekcha manba (Google):</b> {html.escape(fallback_url)}")
    return "\n".join(lines)


def build_job_error_keyboard(job_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="🔄 Qayta urinib ko'rish",
                    callback_data=f"job:retry:{job_id}",
                ),
                InlineKeyboardButton(
                    text="✏️ Kino nomini qo'lda kiritish",
                    callback_data=f"job:manualname:{job_id}",
                ),
            ]
        ]
    )


def build_admin_review_keyboard(
    job_id: int,
    results: list[AsilmediaSearchResult],
) -> InlineKeyboardMarkup:
    rows: list[list[InlineKeyboardButton]] = []
    for idx, item in enumerate(results[:3]):
        short_title = item.title[:34] + ("..." if len(item.title) > 34 else "")
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"✅ Tartib kod bilan joylash ({idx + 1}): {short_title}",
                    callback_data=f"job:approve:{job_id}:{idx}",
                )
            ]
        )
    rows.append(
        [
            InlineKeyboardButton(
                text="📺 Barcha qismlarni yuklash (borini)",
                callback_data=f"job:all_episodes:{job_id}",
            )
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text="🔢 Kodni kiritib yuklash",
                callback_data=f"job:customcode:{job_id}",
            ),
            InlineKeyboardButton(
                text="📥 Faqat botga (kanalsiz)",
                callback_data=f"job:botonly:{job_id}",
            ),
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text="⚙️ Fasl / Qism / Sifat",
                callback_data=f"job:options:{job_id}",
            ),
            InlineKeyboardButton(
                text="🤖 Botdan nom bilan",
                callback_data=f"job:botquery:{job_id}",
            ),
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text="🌐 Boshqa kino (o'zbekcha havola)",
                callback_data=f"job:otherlink:{job_id}",
            )
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text="✏️ Boshqa nom",
                callback_data=f"job:requery:{job_id}",
            ),
            InlineKeyboardButton(
                text="📢 Faqat lavha",
                callback_data=f"job:cliponly:{job_id}",
            ),
            InlineKeyboardButton(
                text="❌ Bekor",
                callback_data=f"job:reject:{job_id}",
            ),
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


class MoviePipeline:
    """Coordinates Gemini identification, Asilmedia search/download, storage, bot upload, and channel posting."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: Database,
        bot: Bot,
        userbot: UserbotPool | UserbotService,
        gemini: GeminiVideoAnalyzer,
        asilmedia: AsilmediaClient,
    ) -> None:
        self.settings = settings
        self.db = db
        self.bot = bot
        self.userbot = userbot
        self.gemini = gemini
        self.asilmedia = asilmedia
        self.work_mode = settings.work_mode
        self.preferred_quality = settings.preferred_quality

    @property
    def channel_bot_username(self) -> str:
        return self.settings.public_bot_username or self.settings.bot_username

    async def _download_clip(
        self,
        *,
        file_id: str,
        file_size: int | None,
        group_chat_id: int,
        group_message_id: int,
        dest_path: Path,
    ) -> Path:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if file_size is not None and file_size <= MAX_BOT_API_DOWNLOAD_BYTES:
            try:
                await self.bot.download(file=file_id, destination=dest_path)
                if dest_path.exists() and dest_path.stat().st_size > 0:
                    return dest_path
            except Exception as exc:
                logger.warning("Bot API download failed, falling back to Userbot: %s", exc)

        return await self.userbot.download_group_video(group_chat_id, group_message_id, dest_path)

    async def _search_ranked(
        self,
        identification: MovieIdentification,
        queries: list[str],
        preferred_year: int | None = None,
    ) -> list[AsilmediaSearchResult]:
        """Asilmediadan ko'proq natija olib, nomi eng o'xshashlarini tanlab, 3 tagacha qaytaradi."""
        raw = await self.asilmedia.search_movies(
            queries=queries,
            preferred_year=preferred_year,
            limit=8,
        )
        return rank_results(identification, raw)[:3]

    async def _find_link_quiet(self, identification: MovieIdentification) -> str | None:
        """Admin qidiruvi uchun: Google'dan o'zbekcha sahifa topadi (guruhga yubormaydi, xato bersa None)."""
        if not self.settings.uzbek_link_search:
            return None
        try:
            return await find_uzbek_movie_link(self.gemini, identification)
        except Exception as exc:
            logger.warning("Google search for admin query failed: %s", exc)
            return None

    async def get_fallback_url(self, job_id: int) -> str | None:
        """Job'da saqlangan Google orqali topilgan o'zbekcha havola (bo'lsa)."""
        job = await self.db.get_job(job_id)
        if job is None or not job.asilmedia_json:
            return None
        try:
            return json.loads(job.asilmedia_json).get("fallback_url")
        except ValueError:
            return None

    async def _post_uzbek_link(
        self,
        job: JobRecord,
        identification: MovieIdentification,
        url: str,
    ) -> None:
        await self._send_group_message(
            job.group_chat_id,
            f"ℹ️ <b>{html.escape(_safe_title(identification))}</b> kinosini botdan yuklab bo'lmadi. "
            f"O'zbekcha versiyasini shu saytda ko'rishingiz mumkin:\n🔗 {html.escape(url)}",
            reply_to_message_id=job.group_message_id or None,
        )

    async def _find_and_post_link(
        self,
        job: JobRecord,
        identification: MovieIdentification,
    ) -> str | None:
        """Google orqali o'zbekcha sahifa topib guruhga yuboradi; xatolik oqimni to'xtatmaydi."""
        try:
            url = await find_uzbek_movie_link(self.gemini, identification)
        except Exception as exc:
            logger.warning("Job #%s: Google fallback search failed: %s", job.id, exc)
            return None
        if url:
            await self._post_uzbek_link(job, identification, url)
        return url

    async def send_uzbek_link_for_job(self, job_id: int) -> str | None:
        """Admin «Boshqa kino» tugmasini bosganda: o'zbekcha havolani topib guruhga yuboradi."""
        job = await self.db.get_job(job_id)
        if job is None or not job.gemini_json:
            raise ValueError(f"Job #{job_id} topilmadi")
        identification = MovieIdentification.model_validate_json(job.gemini_json)
        url = await find_uzbek_movie_link(self.gemini, identification)
        if url:
            await self._post_uzbek_link(job, identification, url)
        return url

    async def create_manual_search_job(
        self,
        *,
        admin_id: int,
        movie_name: str,
        clip_file_id: str = "",
    ) -> tuple[int, MovieIdentification, list[AsilmediaSearchResult]]:
        """Create a confirmation job from a movie name typed directly by an admin."""
        clean_name = movie_name.strip()
        identification = MovieIdentification(
            is_movie_clip=True,
            title_en=clean_name,
            title_uz=clean_name,
            confidence="medium",
            search_queries=[clean_name],
            description_uz="",
            reasoning_uz="Admin tomonidan kiritilgan kino nomi.",
        )
        results = await self._search_ranked(identification, [clean_name])
        identification.confidence = "high" if results else "medium"
        fallback_url = None if results else await self._find_link_quiet(identification)
        job = await self.db.create_job(
            file_unique_id=f"manual_{uuid.uuid4().hex}",
            clip_file_id=clip_file_id,
            group_chat_id=admin_id,
            group_message_id=0,
            sender_id=admin_id,
        )
        if job is None:
            raise RuntimeError("Job yaratib bo'lmadi")
        await self.db.update_job(
            job.id,
            status="awaiting_approval",
            gemini_data=identification.model_dump(),
            asilmedia_data=_asilmedia_payload([clean_name], results, fallback_url),
        )
        return job.id, identification, results

    async def _update_group_status(
        self,
        chat_id: int,
        message_id: int | None,
        text: str,
        reply_to_message_id: int | None = None,
    ) -> None:
        """Edit the 'searching' status message; if that is impossible, send a new message instead."""
        if message_id:
            try:
                await self.bot.edit_message_text(
                    chat_id=chat_id,
                    message_id=message_id,
                    text=text,
                )
                return
            except Exception as exc:
                logger.warning("Could not edit group status message %s: %s", message_id, exc)
        try:
            await self.bot.send_message(
                chat_id=chat_id,
                text=text,
                reply_to_message_id=reply_to_message_id,
                allow_sending_without_reply=True,
            )
        except Exception as exc:
            logger.warning("Could not send group status message to %s: %s", chat_id, exc)

    async def _send_group_message(
        self,
        chat_id: int,
        text: str,
        reply_to_message_id: int | None = None,
    ) -> None:
        try:
            await self.bot.send_message(
                chat_id=chat_id,
                text=text,
                reply_to_message_id=reply_to_message_id,
                allow_sending_without_reply=True,
                disable_web_page_preview=True,
            )
        except Exception as exc:
            logger.warning("Could not send group message to %s: %s", chat_id, exc)

    async def process_incoming_clip(
        self,
        *,
        job: JobRecord,
        file_size: int | None,
        status_message_id: int | None = None,
    ) -> None:
        """Download clip -> identify with Gemini -> announce title -> search Asilmedia."""
        temp_file = self.settings.temp_dir / f"clip_{job.id}_{job.file_unique_id}.mp4"
        try:
            clip_path = await self._download_clip(
                file_id=job.clip_file_id,
                file_size=file_size,
                group_chat_id=job.group_chat_id,
                group_message_id=job.group_message_id,
                dest_path=temp_file,
            )

            identification = await self.gemini.identify_movie(clip_path)

            title = next(
                (
                    value.strip()
                    for value in (
                        identification.title_uz,
                        identification.title_en,
                        identification.title_ru,
                    )
                    if value and value.strip()
                ),
                "",
            )

            # Gemini kino lavhasini tasdiqlamasa yoki nom qaytarmasa,
            # Asilmedia qidiruvini boshlamaymiz va adminlarga xabar beramiz.
            if not identification.is_movie_clip or not title:
                error_text = "Gemini kino nomini aniqlay olmadi."
                await self.db.update_job(
                    job.id,
                    status="failed",
                    gemini_data=identification.model_dump(),
                    error_message=error_text,
                )
                await self._update_group_status(
                    job.group_chat_id,
                    status_message_id,
                    "⚠️ Kino nomini aniqlab bo‘lmadi. "
                    "Admin bilan bog‘laning yoki kuting — admin o‘zi qidirishni boshlaydi.",
                )
                await self._notify_admins(
                    f"⚠️ <b>Kino nomini aniqlab bo‘lmadi</b> (#{job.id}).\n"
                    "Admin kino nomini qo‘lda kiritishi yoki tahlilni qayta boshlashi mumkin:",
                    reply_markup=build_job_error_keyboard(job.id),
                )
                logger.info("Job #%s: Gemini could not identify a movie title.", job.id)
                return

            # Asilmedia qidiruvidan OLDIN guruhdagi xabarni kino nomiga almashtiramiz.
            await self._update_group_status(
                job.group_chat_id,
                status_message_id,
                build_group_info_text(identification),
                reply_to_message_id=job.group_message_id or None,
            )

            queries = [
                q.strip()
                for q in [
                    identification.title_uz,
                    identification.title_en,
                    identification.title_ru,
                    *identification.search_queries,
                ]
                if q and q.strip()
            ]
            results = await self._search_ranked(identification, queries, identification.year)
            fallback_url: str | None = None
            if not results and self.settings.uzbek_link_search:
                fallback_url = await self._find_and_post_link(job, identification)
            asilmedia_payload = _asilmedia_payload(queries, results, fallback_url)

            threshold = self.settings.auto_match_threshold
            auto_candidates = [i for i, r in enumerate(results) if r.score >= threshold]
            review_note: str | None = None

            if self.work_mode == "auto" and auto_candidates:
                # Nomi juda o'xshash natijalar bo'lsa - avtomatik yuklaymiz.
                await self.db.update_job(
                    job.id,
                    status="processing",
                    gemini_data=identification.model_dump(),
                    asilmedia_data=asilmedia_payload,
                )
                for idx in auto_candidates:
                    try:
                        await self.publish_from_job(job.id, result_index=idx)
                    except Exception as exc:
                        if not is_unavailable_error(exc):
                            raise
                        logger.warning("Job #%s: result #%s bot orqali berilmadi: %s", job.id, idx, exc)
                        continue
                    await self._update_group_status(
                        job.group_chat_id,
                        status_message_id,
                        build_group_info_text(identification, footer="✅ <b>Kanalga joylandi!</b>"),
                        reply_to_message_id=job.group_message_id or None,
                    )
                    return

                # Barcha mos natijalar bot orqali berilmadi: havola topib, adminga yuboramiz.
                if fallback_url is None and self.settings.uzbek_link_search:
                    fallback_url = await self._find_and_post_link(job, identification)
                    asilmedia_payload["fallback_url"] = fallback_url
                review_note = (
                    "⚠️ Avto yuklab bo'lmadi: Asilmedia boti bu kinoni bermadi. "
                    "Boshqa natijani tanlang yoki «Boshqa kino» tugmasini bosing."
                )
            elif self.work_mode == "auto":
                best = results[0].score if results else 0.0
                review_note = (
                    f"⚠️ Avto rejim: nomi yetarlicha o'xshash emas (eng yuqori: {int(best * 100)}%, "
                    f"talab: {int(threshold * 100)}%). Tasdiqlang yoki «Boshqa kino» ni bosing."
                )

            await self.db.update_job(
                job.id,
                status="awaiting_approval",
                gemini_data=identification.model_dump(),
                asilmedia_data=asilmedia_payload,
            )
            await self.send_admin_review(
                job.id, identification, results, fallback_url=fallback_url, note=review_note
            )

            # Hybrid rejimida guruhdagi kino nomi haqidagi xabarni saqlab qolamiz:
            # admin so‘rovni tasdiqlashi yoki qidiruvni davom ettirishi mumkin.
        except Exception as exc:
            logger.exception("Failed processing job #%s", job.id)
            await self.db.update_job(job.id, status="failed", error_message=str(exc))
            await self._update_group_status(
                job.group_chat_id,
                status_message_id,
                "⚠️ Videoni aniqlashda xatolik yuz berdi, adminga xabar yuborildi.",
            )
            await self._notify_admins(
                f"❌ Lavhani qayta ishlashda xatolik (#{job.id}):\n"
                f"<code>{html.escape(str(exc)[:600])}</code>\n\n"
                "Pastdagi tugmalar orqali qayta urinib ko‘rishingiz yoki kino nomini "
                "qo‘lda kiritishingiz mumkin:",
                reply_markup=build_job_error_keyboard(job.id),
            )
        finally:
            if temp_file.exists():
                try:
                    temp_file.unlink()
                except OSError:
                    pass

    async def send_admin_review(
        self,
        job_id: int,
        identification: MovieIdentification,
        results: list[AsilmediaSearchResult],
        fallback_url: str | None = None,
        note: str | None = None,
    ) -> None:
        job = await self.db.get_job(job_id)
        if job is None:
            return
        if fallback_url is None and job.asilmedia_json:
            try:
                fallback_url = json.loads(job.asilmedia_json).get("fallback_url")
            except ValueError:
                pass
        primary_query = identification.title_uz or identification.title_en or "kino"
        search_url = self.asilmedia.build_search_url(primary_query)
        next_code = await self.db.get_next_sequential_code(self.settings.next_movie_code)
        caption = build_admin_review_text(
            job_id,
            identification,
            results,
            search_url,
            next_code=next_code,
            fallback_url=fallback_url,
            note=note,
        )
        keyboard = build_admin_review_keyboard(job_id, results)
        fits_caption = len(caption) <= 1024

        for admin_id in await self.db.get_all_admin_ids(self.settings.admin_ids):
            try:
                if job.clip_file_id:
                    try:
                        sent = await self.bot.send_video(
                            chat_id=admin_id,
                            video=job.clip_file_id,
                            caption=caption if fits_caption else f"🎥 <b>Kino tasdiqlash (#{job_id})</b>",
                            reply_markup=keyboard if fits_caption else None,
                        )
                        if not fits_caption:
                            sent = await self.bot.send_message(
                                chat_id=admin_id,
                                text=caption,
                                reply_markup=keyboard,
                                disable_web_page_preview=True,
                            )
                    except Exception as video_exc:
                        logger.warning("send_video failed for admin %s (%s), falling back to text", admin_id, video_exc)
                        sent = await self.bot.send_message(
                            chat_id=admin_id,
                            text=caption,
                            reply_markup=keyboard,
                            disable_web_page_preview=True,
                        )
                else:
                    sent = await self.bot.send_message(
                        chat_id=admin_id,
                        text=caption,
                        reply_markup=keyboard,
                        disable_web_page_preview=True,
                    )
                await self.db.update_job(job_id, admin_message_id=sent.message_id)
            except Exception as exc:
                logger.warning("Failed sending review to admin %s: %s", admin_id, exc)

    async def assign_manual_name_to_job(
        self, job_id: int, movie_name: str
    ) -> tuple[MovieIdentification, list[AsilmediaSearchResult]]:
        """Attach a manually entered movie name to an existing clip job (e.g. after Gemini failure)."""
        job = await self.db.get_job(job_id)
        if job is None:
            raise ValueError(f"Job #{job_id} topilmadi")
        clean_name = movie_name.strip()
        identification = MovieIdentification(
            is_movie_clip=True,
            title_en=clean_name,
            title_uz=clean_name,
            confidence="medium",
            search_queries=[clean_name],
            reasoning_uz="Admin tomonidan qo'lda kiritilgan nom.",
        )
        results = await self._search_ranked(identification, [clean_name])
        identification.confidence = "high" if results else "medium"
        fallback_url = None if results else await self._find_link_quiet(identification)
        await self.db.update_job(
            job_id,
            status="awaiting_approval",
            gemini_data=identification.model_dump(),
            asilmedia_data=_asilmedia_payload([clean_name], results, fallback_url),
            error_message="",
        )
        return identification, results

    async def requery_asilmedia(
        self, job_id: int, custom_query: str
    ) -> tuple[MovieIdentification, list[AsilmediaSearchResult]]:
        job = await self.db.get_job(job_id)
        if job is None or not job.gemini_json:
            raise ValueError(f"Job #{job_id} topilmadi")
        identification = MovieIdentification.model_validate_json(job.gemini_json)
        results = await self._search_ranked(identification, [custom_query], identification.year)
        fallback_url = None if results else await self._find_link_quiet(identification)
        await self.db.update_job(
            job_id,
            asilmedia_data=_asilmedia_payload([custom_query], results, fallback_url),
            status="awaiting_approval",
        )
        return identification, results

    async def _maybe_upload_to_public_bot(
        self,
        *,
        storage_message_id: int,
        movie_title: str,
        custom_code: int | None = None,
    ) -> str | None:
        if not (self.settings.upload_to_public_bot and self.settings.public_bot_username):
            return str(custom_code) if custom_code is not None else None
        sequential_next = await self.db.get_next_sequential_code(self.settings.next_movie_code)
        start_code = custom_code if custom_code is not None else sequential_next
        accepted_code = await self.userbot.upload_storage_movie_to_public_bot(
            public_bot_username=self.settings.public_bot_username,
            storage_chat_id=self.settings.storage_channel_id,
            storage_message_id=storage_message_id,
            start_code=start_code,
            movie_title=movie_title,
            movie_caption=f"🎬 {movie_title}",
        )
        if custom_code is None or accepted_code >= sequential_next:
            await self.db.set_next_sequential_code(accepted_code + 1)
        return str(accepted_code)

    async def publish_from_job(
        self,
        job_id: int,
        *,
        result_index: int | None = None,
        use_bot_query_fallback: bool = False,
        clip_only: bool = False,
        options: DownloadOptions | None = None,
        custom_code: int | None = None,
        post_to_channel: bool = True,
    ) -> MovieRecord | None:
        """Fetch movie/episodes from Asilmedia bot -> store -> upload to @UzKinoMov1eBot -> post to channel."""
        job = await self.db.get_job(job_id)
        if job is None:
            raise ValueError(f"Job #{job_id} topilmadi")
        if not job.gemini_json:
            raise ValueError(f"Job #{job_id} uchun ma'lumot yo'q")

        identification = MovieIdentification.model_validate_json(job.gemini_json)
        asil_data: dict[str, Any] = json.loads(job.asilmedia_json) if job.asilmedia_json else {}
        raw_results = asil_data.get("results", [])

        selected_result: AsilmediaSearchResult | None = None
        if result_index is not None and 0 <= result_index < len(raw_results):
            selected_result = AsilmediaSearchResult(**raw_results[result_index])

        opts = options or DownloadOptions(
            season=identification.season or 1,
            episode_start=identification.episode or 1,
            episode_end=identification.episode or 1,
            quality=self.preferred_quality,
        )

        movie_record: MovieRecord | None = None
        movie_title = selected_result.title if selected_result else _safe_title(identification)
        poster_url: str | None = None

        if not clip_only:
            bot_username = self.settings.asilmedia_bot_username
            start_payload: str | None = None
            fallback_query: str | None = None
            source_url: str | None = selected_result.url if selected_result else None

            if selected_result is not None:
                details: AsilmediaMovieDetails = await self.asilmedia.resolve_movie_details(selected_result)
                poster_url = details.poster_url
                if details.bot_link is not None:
                    bot_username = details.bot_link.bot_username
                    start_payload = details.bot_link.start_payload
                else:
                    fallback_query = identification.title_uz or identification.title_en or selected_result.title
            elif use_bot_query_fallback:
                fallback_query = identification.title_uz or identification.title_en or identification.title_ru

            if start_payload or fallback_query:
                if opts.episode_end > opts.episode_start:
                    saved_episodes = await self.userbot.fetch_episode_range_to_storage(
                        bot_username=bot_username,
                        storage_chat_id=self.settings.storage_channel_id,
                        start_payload=start_payload,
                        fallback_query=fallback_query,
                        preferred_quality=opts.quality,
                        target_season=opts.season,
                        episode_start=opts.episode_start,
                        episode_end=opts.episode_end,
                        base_title=movie_title,
                    )
                    if not saved_episodes:
                        raise RuntimeError("Hech bir qism yuklab olinmadi")
                    first_msg_id = saved_episodes[0][1]
                    explicit_code = await self._maybe_upload_to_public_bot(
                        storage_message_id=first_msg_id,
                        movie_title=movie_title,
                        custom_code=custom_code,
                    )

                    movie_record = await self.db.save_movie(
                        title=movie_title,
                        year=selected_result.year if selected_result else identification.year,
                        storage_chat_id=self.settings.storage_channel_id,
                        storage_message_id=first_msg_id,
                        source_url=source_url,
                        code=explicit_code,
                    )
                    await self.db.increment_daily_asilmedia_count(len(saved_episodes))
                    for ep_num, msg_id in saved_episodes:
                        await self.db.add_movie_episode(
                            movie_id=movie_record.id,
                            season=opts.season,
                            episode=ep_num,
                            quality=opts.quality,
                            storage_chat_id=self.settings.storage_channel_id,
                            storage_message_id=msg_id,
                        )
                else:
                    storage_msg_id = await self.userbot.fetch_movie_to_storage(
                        bot_username=bot_username,
                        storage_chat_id=self.settings.storage_channel_id,
                        start_payload=start_payload,
                        fallback_query=fallback_query,
                        preferred_quality=opts.quality,
                        target_season=opts.season,
                        target_episode=opts.episode_start,
                        storage_caption=f"🎬 {movie_title}",
                    )
                    await self.db.increment_daily_asilmedia_count(1)
                    explicit_code = await self._maybe_upload_to_public_bot(
                        storage_message_id=storage_msg_id,
                        movie_title=movie_title,
                        custom_code=custom_code,
                    )

                    movie_record = await self.db.save_movie(
                        title=movie_title,
                        year=selected_result.year if selected_result else identification.year,
                        storage_chat_id=self.settings.storage_channel_id,
                        storage_message_id=storage_msg_id,
                        source_url=source_url,
                        code=explicit_code,
                    )
                    await self.db.add_movie_episode(
                        movie_id=movie_record.id,
                        season=opts.season,
                        episode=opts.episode_start,
                        quality=opts.quality,
                        storage_chat_id=self.settings.storage_channel_id,
                        storage_message_id=storage_msg_id,
                    )

        channel_bot = self.channel_bot_username
        display_title = (
            selected_result.title
            if (selected_result and not job.clip_file_id)
            else _safe_title(identification)
        )
        movie_code = movie_record.code if movie_record else None
        caption = build_channel_caption(
            title=display_title,
            description_uz=identification.description_uz,
            movie_code=movie_code,
            bot_username=channel_bot,
        )
        # Kod bo'lmasa "?start=None" havolali tugma yaratmaymiz.
        reply_markup = build_channel_keyboard(movie_code, channel_bot) if movie_code else None

        if post_to_channel:
            if job.clip_file_id:
                await self.bot.send_video(
                    chat_id=self.settings.target_channel_id,
                    video=job.clip_file_id,
                    caption=caption,
                    reply_markup=reply_markup,
                )
            elif poster_url:
                try:
                    await self.bot.send_photo(
                        chat_id=self.settings.target_channel_id,
                        photo=poster_url,
                        caption=caption,
                        reply_markup=reply_markup,
                    )
                except Exception as exc:
                    logger.warning("Failed sending poster photo %s, falling back to text: %s", poster_url, exc)
                    await self.bot.send_message(
                        chat_id=self.settings.target_channel_id,
                        text=caption,
                        reply_markup=reply_markup,
                        disable_web_page_preview=True,
                    )
            else:
                await self.bot.send_message(
                    chat_id=self.settings.target_channel_id,
                    text=caption,
                    reply_markup=reply_markup,
                    disable_web_page_preview=True,
                )

        await self.db.update_job(
            job_id,
            status="published",
            movie_code=movie_code,
        )
        return movie_record

    async def publish_all_series_from_job(
        self,
        job_id: int,
        *,
        result_index: int | None = 0,
        post_to_channel: bool = True,
        progress_chat_id: int | None = None,
    ) -> tuple[MovieRecord, int, str | None]:
        """
        Download all available seasons/episodes of a series from Asilmedia bot (up to daily limit),
        save them into storage + DB + public bot, and publish the series post to the channel.
        Returns (MovieRecord, saved_episodes_count, stop_reason).
        """
        job = await self.db.get_job(job_id)
        if job is None:
            raise ValueError(f"Job #{job_id} topilmadi")
        if not job.gemini_json:
            raise ValueError(f"Job #{job_id} uchun ma'lumot yo'q")

        identification = MovieIdentification.model_validate_json(job.gemini_json)
        asil_data: dict[str, Any] = json.loads(job.asilmedia_json) if job.asilmedia_json else {}
        raw_results = asil_data.get("results", [])

        selected_result: AsilmediaSearchResult | None = None
        if result_index is not None and 0 <= result_index < len(raw_results):
            selected_result = AsilmediaSearchResult(**raw_results[result_index])

        movie_title = selected_result.title if selected_result else _safe_title(identification)
        bot_username = self.settings.asilmedia_bot_username
        start_payload: str | None = None
        fallback_query: str | None = None
        poster_url: str | None = None
        source_url: str | None = selected_result.url if selected_result else None

        if selected_result is not None:
            details = await self.asilmedia.resolve_movie_details(selected_result)
            poster_url = details.poster_url
            if details.bot_link is not None:
                bot_username = details.bot_link.bot_username
                start_payload = details.bot_link.start_payload
            else:
                fallback_query = identification.title_uz or identification.title_en or selected_result.title
        else:
            fallback_query = identification.title_uz or identification.title_en or identification.title_ru

        if isinstance(self.userbot, UserbotPool):
            pool_size = len(await self.userbot.get_pool_status())
            remaining = max(12, pool_size * 15)
        else:
            remaining = 30

        async def _on_progress(count: int, season: int, ep: int) -> None:
            if progress_chat_id is not None:
                try:
                    await self.bot.send_message(
                        chat_id=progress_chat_id,
                        text=f"⏳ Serial yuklanmoqda: <b>{count}</b> ta qism saqlandi ({season}-fasl {ep}-qism)...",
                    )
                except Exception:
                    pass

        saved_episodes, stop_reason = await self.userbot.fetch_all_series_to_storage(
            bot_username=bot_username,
            storage_chat_id=self.settings.storage_channel_id,
            start_payload=start_payload,
            fallback_query=fallback_query,
            preferred_quality=self.preferred_quality,
            base_title=movie_title,
            max_episodes=remaining,
            progress_callback=_on_progress,
        )
        if not saved_episodes:
            raise RuntimeError(stop_reason or "Hech bir qism yuklab olinmadi")
        await self.db.increment_daily_asilmedia_count(len(saved_episodes))

        first_msg_id = saved_episodes[0][2]
        uploaded_codes: list[str] = []
        if self.settings.upload_to_public_bot and self.settings.public_bot_username:
            for season_n, ep_n, msg_id in saved_episodes:
                try:
                    code_str = await self._maybe_upload_to_public_bot(
                        storage_message_id=msg_id,
                        movie_title=f"{movie_title} ({season_n}-fasl {ep_n}-qism)",
                    )
                    if code_str:
                        uploaded_codes.append(code_str)
                except Exception as exc:
                    logger.warning("Public bot upload stopped at %s-fasl %s-qism: %s", season_n, ep_n, exc)
                    break

        primary_code = uploaded_codes[0] if uploaded_codes else None
        movie_record = await self.db.save_movie(
            title=movie_title,
            year=selected_result.year if selected_result else identification.year,
            storage_chat_id=self.settings.storage_channel_id,
            storage_message_id=first_msg_id,
            source_url=source_url,
            code=primary_code,
        )
        for season_n, ep_n, msg_id in saved_episodes:
            await self.db.add_movie_episode(
                movie_id=movie_record.id,
                season=season_n,
                episode=ep_n,
                quality=self.preferred_quality,
                storage_chat_id=self.settings.storage_channel_id,
                storage_message_id=msg_id,
            )

        if post_to_channel:
            display_title = (
                selected_result.title
                if (selected_result and not job.clip_file_id)
                else _safe_title(identification)
            )
            extra_info = f"📺 Jami yuklangan qismlar: {len(saved_episodes)} ta"
            if len(uploaded_codes) > 1:
                extra_info += f"\n🔢 @{self.channel_bot_username} kodlari: {uploaded_codes[0]}–{uploaded_codes[-1]}"
            desc = f"{identification.description_uz}\n{extra_info}".strip()
            caption = build_channel_caption(
                title=display_title,
                description_uz=desc,
                movie_code=movie_record.code,
                bot_username=self.channel_bot_username,
            )
            reply_markup: InlineKeyboardMarkup | None = None
            if movie_record.code:
                buttons = [
                    [
                        InlineKeyboardButton(
                            text=f"📺 Barcha qismlar ({len(saved_episodes)} ta)",
                            url=f"https://t.me/{self.settings.bot_username}?start={movie_record.code}",
                        )
                    ]
                ]
                if self.settings.public_bot_username:
                    buttons.append(
                        [
                            InlineKeyboardButton(
                                text="🎬 Tomosha qilish (1-qism)",
                                url=f"https://t.me/{self.channel_bot_username}?start={movie_record.code}",
                            )
                        ]
                    )
                reply_markup = InlineKeyboardMarkup(inline_keyboard=buttons)

            if job.clip_file_id:
                await self.bot.send_video(
                    chat_id=self.settings.target_channel_id,
                    video=job.clip_file_id,
                    caption=caption,
                    reply_markup=reply_markup,
                )
            elif poster_url:
                try:
                    await self.bot.send_photo(
                        chat_id=self.settings.target_channel_id,
                        photo=poster_url,
                        caption=caption,
                        reply_markup=reply_markup,
                    )
                except Exception:
                    await self.bot.send_message(
                        chat_id=self.settings.target_channel_id,
                        text=caption,
                        reply_markup=reply_markup,
                        disable_web_page_preview=True,
                    )
            else:
                await self.bot.send_message(
                    chat_id=self.settings.target_channel_id,
                    text=caption,
                    reply_markup=reply_markup,
                    disable_web_page_preview=True,
                )

        await self.db.update_job(job_id, status="published", movie_code=movie_record.code)
        return movie_record, len(saved_episodes), stop_reason

    async def _notify_admins(
        self,
        text: str,
        reply_markup: InlineKeyboardMarkup | None = None,
    ) -> None:
        for admin_id in await self.db.get_all_admin_ids(self.settings.admin_ids):
            try:
                await self.bot.send_message(
                    chat_id=admin_id,
                    text=text,
                    reply_markup=reply_markup,
                    disable_web_page_preview=True,
                )
            except Exception as exc:
                logger.warning("Failed to notify admin %s: %s", admin_id, exc)