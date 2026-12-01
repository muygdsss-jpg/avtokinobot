from __future__ import annotations

import asyncio
import html
import json
import logging

from aiogram import F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from src.config import Settings
from src.db import Database, MovieEpisodeRecord, MovieRecord
from src.pipeline import (
    MoviePipeline,
    build_admin_review_keyboard,
    build_admin_review_text,
    parse_download_options,
)

logger = logging.getLogger(__name__)


def _extract_video_meta(message: Message) -> tuple[str, str, int | None] | None:
    """Return (file_id, file_unique_id, file_size) if message contains a video/animation clip."""
    if message.video:
        return message.video.file_id, message.video.file_unique_id, message.video.file_size
    if message.animation:
        return message.animation.file_id, message.animation.file_unique_id, message.animation.file_size
    if message.document and (message.document.mime_type or "").startswith("video/"):
        return message.document.file_id, message.document.file_unique_id, message.document.file_size
    return None


async def _send_movie_or_episodes_to_user(
    message: Message,
    db: Database,
    movie: MovieRecord,
    bot_username: str,
) -> None:
    episodes = await db.get_movie_episodes(movie.id)
    if len(episodes) <= 1:
        caption = (
            f"🎬 <b>{html.escape(movie.title)}</b>\n"
            f"🔢 Kodi: <code>{movie.code}</code>\n\n"
            f"📢 @{bot_username}"
        )
        await message.bot.copy_message(
            chat_id=message.chat.id,
            from_chat_id=movie.storage_chat_id,
            message_id=movie.storage_message_id,
            caption=caption,
        )
        return

    rows: list[list[InlineKeyboardButton]] = []
    current_row: list[InlineKeyboardButton] = []
    for ep in episodes:
        btn = InlineKeyboardButton(
            text=f"📺 {ep.season}-fasl {ep.episode}-qism ({ep.quality})",
            callback_data=f"ep:one:{movie.code}:{ep.id}",
        )
        current_row.append(btn)
        if len(current_row) == 2:
            rows.append(current_row)
            current_row = []
    if current_row:
        rows.append(current_row)
    rows.append(
        [
            InlineKeyboardButton(
                text=f"📥 Barcha qismlarni yuborish ({len(episodes)} ta)",
                callback_data=f"ep:all:{movie.code}",
            )
        ]
    )
    await message.answer(
        f"🎬 <b>{html.escape(movie.title)}</b>\n"
        f"🔢 Kodi: <code>{movie.code}</code>\n\n"
        f"Kerakli qismni tanlang:",
        reply_markup=InlineKeyboardMarkup(inline_keyboard=rows),
    )


async def _copy_episode_to_chat(
    bot: object,
    chat_id: int,
    movie: MovieRecord,
    ep: MovieEpisodeRecord,
    bot_username: str,
) -> None:
    caption = (
        f"🎬 <b>{html.escape(movie.title)}</b>\n"
        f"📺 {ep.season}-fasl, {ep.episode}-qism ({ep.quality})\n"
        f"🔢 Kodi: <code>{movie.code}</code>\n\n"
        f"📢 @{bot_username}"
    )
    await bot.copy_message(
        chat_id=chat_id,
        from_chat_id=ep.storage_chat_id,
        message_id=ep.storage_message_id,
        caption=caption,
    )


def create_router(
    *,
    settings: Settings,
    db: Database,
    pipeline: MoviePipeline,
) -> Router:
    router = Router()
    pending_admin_input: dict[int, tuple[str, int]] = {}  # user_id -> ("requery"|"options", job_id)
    background_tasks: set[asyncio.Task[None]] = set()

    async def is_admin(user_id: int | None) -> bool:
        if user_id is None:
            return False
        return user_id in await db.get_all_admin_ids(settings.admin_ids)

    @router.message(F.chat.id == settings.discussion_group_id)
    async def on_discussion_group_message(message: Message) -> None:
        meta = _extract_video_meta(message)
        if meta is None:
            return
        file_id, file_unique_id, file_size = meta
        sender_id = message.from_user.id if message.from_user else None

        job = await db.create_job(
            file_unique_id=file_unique_id,
            clip_file_id=file_id,
            group_chat_id=message.chat.id,
            group_message_id=message.message_id,
            sender_id=sender_id,
        )
        if job is None:
            logger.info("Duplicate clip %s ignored.", file_unique_id)
            return

        logger.info("Queued job #%s from discussion group msg %s", job.id, message.message_id)
        task = asyncio.create_task(pipeline.process_incoming_clip(job=job, file_size=file_size))
        background_tasks.add(task)
        task.add_done_callback(background_tasks.discard)

    @router.message(CommandStart(), F.chat.type == "private")
    async def on_start(message: Message) -> None:
        args = (message.text or "").split(maxsplit=1)
        if len(args) == 2:
            code = args[1].strip()
            movie = await db.get_movie_by_code(code)
            if movie is not None:
                await _send_movie_or_episodes_to_user(message, db, movie, pipeline.channel_bot_username)
                return
            await message.answer("⚠️ Bunday kodli kino topilmadi.")
            return

        user_id = message.from_user.id if message.from_user else None
        if await is_admin(user_id):
            daily_used = await db.get_daily_asilmedia_count()
            next_code = await db.get_next_sequential_code(settings.next_movie_code)
            await message.answer(
                "👋 <b>Assalomu alaykum, Admin!</b>\n\n"
                "📖 <b>Admin qo'llanmasi:</b>\n"
                "1️⃣ <b>Guruh orqali (AI):</b> Muhokama guruhiga qisqa video lavha tashlang — AI kinoni aniqlab sizga tasdiqlashga yuboradi.\n"
                "2️⃣ <b>Nom yozib yuklash:</b> Menga kino yoki serial nomini yozib yuboring (masalan: <code>Mentalist</code> yoki <code>Muqaddima</code>).\n"
                "3️⃣ <b>Video + Nom:</b> Menga qisqa video ostiga kino nomini yozib yuborsangiz, shu video bilan post tayyorlayman.\n"
                "4️⃣ <b>Seriallar:</b> Tasdiqlash kartochkasida <b>«📺 Barcha qismlarni yuklash»</b> (borini yuklaydi) yoki <b>«⚙️ Fasl / Qism / Sifat»</b> tugmasini bosing.\n"
                f"5️⃣ <b>Asilmedia kunlik limiti:</b> 1 kunda 30 ta kino/qism olish mumkin (bugun: <b>{daily_used}/30</b>). Navbatdagi kod: <code>{next_code}</code>\n\n"
                "🛠 <b>Admin buyruqlari:</b>\n"
                "• /mode — <code>hybrid</code> (tasdiqli) / <code>auto</code> rejim\n"
                "• /quality <code>720p</code> — standart video sifati\n"
                "• /setcode <code>1032</code> — navbatdagi kodni o'rnatish\n"
                "• /search <code>nom</code> — Asilmediadan tezkor qidirish\n"
                "• /addadmin <code>ID</code> | /deladmin <code>ID</code> | /admins — adminlar\n"
                "• /stats — umumiy va kunlik statistika"
            )
            return

        await message.answer(
            "👋 <b>Assalomu alaykum! Kino botga xush kelibsiz.</b>\n\n"
            "📖 <b>Botdan foydalanish qo'llanmasi:</b>\n"
            "1️⃣ Kanaldagi kino yoki serial postlari ostidagi <b>«🎬 Tomosha qilish»</b> tugmasini bosing.\n"
            "2️⃣ Yoki shu yerga kino <b>kodini</b> (masalan: <code>1032</code>) yozib yuboring.\n"
            "3️⃣ Yoki kino <b>nomini</b> yozib bazadan qidiring.\n"
            "4️⃣ Serial bo'lsa, chiqqan tugmalar orqali kerakli <b>fasl va qismni</b> tanlang."
        )

    @router.message(Command("mode"), F.chat.type == "private")
    async def on_mode(message: Message) -> None:
        if not await is_admin(message.from_user.id if message.from_user else None):
            return
        pipeline.work_mode = "auto" if pipeline.work_mode == "hybrid" else "hybrid"
        mode_label = (
            "🤖 To'liq avtomatik (auto)"
            if pipeline.work_mode == "auto"
            else "🛡 Admin tasdiqlashi bilan (hybrid)"
        )
        await message.answer(f"Ish rejimi o'zgartirildi: <b>{mode_label}</b>")

    @router.message(Command("quality"), F.chat.type == "private")
    async def on_quality(message: Message) -> None:
        if not await is_admin(message.from_user.id if message.from_user else None):
            return
        parts = (message.text or "").split(maxsplit=1)
        if len(parts) < 2 or not parts[1].strip():
            await message.answer(
                f"Hozirgi standart sifat: <b>{html.escape(pipeline.preferred_quality)}</b>\n"
                "O'zgartirish: <code>/quality 1080p</code> yoki <code>/quality 720p</code> yoki <code>/quality 480p</code>"
            )
            return
        opts = parse_download_options(parts[1].strip(), default_quality=pipeline.preferred_quality)
        pipeline.preferred_quality = opts.quality
        await message.answer(f"Standart video sifati o'zgartirildi: <b>{html.escape(pipeline.preferred_quality)}</b>")

    @router.message(Command("setcode"), F.chat.type == "private")
    async def on_setcode(message: Message) -> None:
        if not await is_admin(message.from_user.id if message.from_user else None):
            return
        parts = (message.text or "").split(maxsplit=1)
        if len(parts) < 2 or not parts[1].strip().isdigit():
            current = await db.get_next_sequential_code(settings.next_movie_code)
            await message.answer(
                f"🔢 Keyingi kino kodi: <code>{current}</code>\n"
                "O'zgartirish: <code>/setcode 1032</code>"
            )
            return
        new_code = int(parts[1].strip())
        await db.set_next_sequential_code(new_code)
        await message.answer(f"✅ Keyingi kino kodi <code>{new_code}</code> ga o'rnatildi.")

    @router.message(Command("addadmin"), F.chat.type == "private")
    async def on_addadmin(message: Message) -> None:
        sender_id = message.from_user.id if message.from_user else None
        if not await is_admin(sender_id):
            return
        parts = (message.text or "").split(maxsplit=1)
        target_id: int | None = None
        if len(parts) == 2 and parts[1].strip().lstrip("-").isdigit():
            target_id = int(parts[1].strip())
        elif message.reply_to_message and message.reply_to_message.forward_from:
            target_id = message.reply_to_message.forward_from.id
        if target_id is None:
            await message.answer(
                "Foydalanish: <code>/addadmin 123456789</code>\n"
                "Eslatma: Yangi admin botga kirib <code>/start</code> bosgan bo'lishi kerak."
            )
            return
        added = await db.add_admin(target_id, added_by=sender_id)
        if added:
            await message.answer(f"✅ Yangi admin qo'shildi: <code>{target_id}</code>")
            try:
                await message.bot.send_message(
                    chat_id=target_id,
                    text="🎉 Sizga admin huquqi berildi! Qo'llanma uchun /start bosing.",
                )
            except Exception:
                pass
        else:
            await message.answer(f"ℹ️ <code>{target_id}</code> allaqachon adminlar ro'yxatida bor.")

    @router.message(Command("deladmin"), F.chat.type == "private")
    async def on_deladmin(message: Message) -> None:
        if not await is_admin(message.from_user.id if message.from_user else None):
            return
        parts = (message.text or "").split(maxsplit=1)
        if len(parts) < 2 or not parts[1].strip().lstrip("-").isdigit():
            await message.answer("Foydalanish: <code>/deladmin 123456789</code>")
            return
        target_id = int(parts[1].strip())
        if target_id in settings.admin_ids:
            await message.answer("⚠️ Asosiy (.env dagi) adminni o'chirib bo'lmaydi.")
            return
        removed = await db.remove_admin(target_id)
        if removed:
            await message.answer(f"🗑 Admin o'chirildi: <code>{target_id}</code>")
        else:
            await message.answer(f"⚠️ <code>{target_id}</code> qo'shilgan adminlar ichida topilmadi.")

    @router.message(Command("admins"), F.chat.type == "private")
    async def on_admins(message: Message) -> None:
        if not await is_admin(message.from_user.id if message.from_user else None):
            return
        all_admins = await db.get_all_admin_ids(settings.admin_ids)
        lines = ["👮 <b>Bot adminlari:</b>"]
        for aid in all_admins:
            tag = " (asosiy)" if aid in settings.admin_ids else " (qo'shilgan)"
            lines.append(f"• <code>{aid}</code>{tag}")
        lines.append("\nQo'shish: <code>/addadmin ID</code> | O'chirish: <code>/deladmin ID</code>")
        await message.answer("\n".join(lines))

    @router.message(Command("stats"), F.chat.type == "private")
    async def on_stats(message: Message) -> None:
        if not await is_admin(message.from_user.id if message.from_user else None):
            return
        stats = await db.get_stats()
        next_code = await db.get_next_sequential_code(settings.next_movie_code)
        daily_used = await db.get_daily_asilmedia_count()
        await message.answer(
            "📊 <b>Bot statistikasi:</b>\n"
            f"🎬 Bazadagi kinolar: <b>{stats['movies']}</b>\n"
            f"📥 Jami lavhalar: <b>{stats['jobs_total']}</b>\n"
            f"✅ Kanalga joylanganlar: <b>{stats['jobs_published']}</b>\n"
            f"📅 Bugun Asilmediadan olingan: <b>{daily_used} / 30</b>\n"
            f"🔢 Keyingi kod: <code>{next_code}</code>"
        )

    @router.message(Command("search"), F.chat.type == "private")
    async def on_admin_search(message: Message) -> None:
        user_id = message.from_user.id if message.from_user else None
        if not await is_admin(user_id):
            return
        assert user_id is not None
        parts = (message.text or "").split(maxsplit=1)
        if len(parts) < 2 or not parts[1].strip():
            await message.answer("Foydalanish: <code>/search Muqaddima</code>")
            return
        query = parts[1].strip()
        await message.answer(f"🔎 <b>{html.escape(query)}</b> bo'yicha Asilmediadan qidirilmoqda...")
        job_id, identification, results = await pipeline.create_manual_search_job(
            admin_id=user_id,
            movie_name=query,
        )
        next_code = await db.get_next_sequential_code(settings.next_movie_code)
        caption = build_admin_review_text(
            job_id,
            identification,
            results,
            pipeline.asilmedia.build_search_url(query),
            next_code=next_code,
        )
        keyboard = build_admin_review_keyboard(job_id, results)
        await message.answer(caption, reply_markup=keyboard, disable_web_page_preview=True)

    @router.message(F.chat.type == "private", F.video | F.animation)
    async def on_admin_private_video(message: Message) -> None:
        user_id = message.from_user.id if message.from_user else None
        if not await is_admin(user_id):
            return
        assert user_id is not None
        meta = _extract_video_meta(message)
        if meta is None:
            return
        file_id, file_unique_id, file_size = meta
        caption = (message.caption or "").strip()
        if caption:
            job_id, identification, results = await pipeline.create_manual_search_job(
                admin_id=user_id,
                movie_name=caption,
                clip_file_id=file_id,
            )
            await pipeline.send_admin_review(job_id, identification, results)
            return

        job = await db.create_job(
            file_unique_id=file_unique_id,
            clip_file_id=file_id,
            group_chat_id=message.chat.id,
            group_message_id=message.message_id,
            sender_id=user_id,
        )
        if job is None:
            await message.answer("⚠️ Bu lavha avval ham yuborilgan.")
            return
        await message.answer("⏳ Lavha Gemini orqali tahlil qilinmoqda...")
        task = asyncio.create_task(pipeline.process_incoming_clip(job=job, file_size=file_size))
        background_tasks.add(task)
        task.add_done_callback(background_tasks.discard)

    @router.callback_query(F.data.startswith("ep:"))
    async def on_episode_callback(callback: CallbackQuery) -> None:
        parts = (callback.data or "").split(":")
        mode = parts[1]
        code = parts[2]
        movie = await db.get_movie_by_code(code)
        if movie is None:
            await callback.answer("Kino topilmadi", show_alert=True)
            return
        episodes = await db.get_movie_episodes(movie.id)
        if not episodes:
            await callback.answer("Qismlar topilmadi", show_alert=True)
            return
        await callback.answer()
        chat_id = callback.message.chat.id if callback.message else callback.from_user.id
        if mode == "one":
            ep_id = int(parts[3])
            target = next((e for e in episodes if e.id == ep_id), None)
            if target:
                await _copy_episode_to_chat(callback.bot, chat_id, movie, target, pipeline.channel_bot_username)
        elif mode == "all":
            for ep in episodes:
                await _copy_episode_to_chat(callback.bot, chat_id, movie, ep, pipeline.channel_bot_username)
                await asyncio.sleep(0.3)

    @router.callback_query(F.data.startswith("job:"))
    async def on_job_callback(callback: CallbackQuery) -> None:
        user_id = callback.from_user.id if callback.from_user else None
        if not await is_admin(user_id):
            await callback.answer("Ruxsat yo'q", show_alert=True)
            return
        assert user_id is not None

        parts = (callback.data or "").split(":")
        action = parts[1]
        job_id = int(parts[2])

        job = await db.get_job(job_id)
        if job is None:
            await callback.answer("So'rov topilmadi", show_alert=True)
            return
        if job.status in ("published", "processing"):
            await callback.answer("Bu lavha allaqachon ishlanmoqda yoki joylangan", show_alert=True)
            return

        if action == "reject":
            await db.update_job(job_id, status="rejected")
            await callback.answer("Bekor qilindi")
            if callback.message:
                await callback.message.edit_reply_markup(reply_markup=None)
                await callback.message.reply("❌ Ushbu kino posti bekor qilindi.")
            return

        if action == "requery":
            pending_admin_input[user_id] = ("requery", job_id)
            await callback.answer()
            if callback.message:
                await callback.message.reply(
                    f"✏️ <b>#{job_id}</b> uchun yangi kino nomini yozib yuboring (masalan: <code>Inception 2010</code>):"
                )
            return

        if action == "manualname":
            pending_admin_input[user_id] = ("manualname", job_id)
            await callback.answer()
            if callback.message:
                await callback.message.reply(
                    f"✏️ <b>#{job_id}</b> lavha uchun kino nomini yozib yuboring (masalan: <code>Resident Evil 2002</code>):"
                )
            return

        if action == "retry":
            await db.update_job(job_id, status="pending_analysis", error_message="")
            await callback.answer("Qayta tahlil boshlandi...", show_alert=False)
            if callback.message:
                await callback.message.edit_reply_markup(reply_markup=None)
                await callback.message.reply(f"🔄 <b>#{job_id}</b> lavhasi qaytadan Gemini orqali tahlil qilinmoqda...")
            task = asyncio.create_task(pipeline.process_incoming_clip(job=job, file_size=None))
            background_tasks.add(task)
            task.add_done_callback(background_tasks.discard)
            return

        if action == "options":
            pending_admin_input[user_id] = ("options", job_id)
            await callback.answer()
            if callback.message:
                await callback.message.reply(
                    f"⚙️ <b>#{job_id}</b> uchun fasl, qism yoki sifatni yozib yuboring:\n\n"
                    "Misollar:\n"
                    "• <code>1080p</code> (faqat sifatni tanlash)\n"
                    "• <code>2-fasl 5-qism 720p</code> (bitta qism)\n"
                    "• <code>1-fasl 1-5 qism 720p</code> (1 dan 5-qismgacha yuklash)"
                )
            return

        if action == "customcode":
            pending_admin_input[user_id] = ("customcode", job_id)
            next_code = await db.get_next_sequential_code(settings.next_movie_code)
            await callback.answer()
            if callback.message:
                await callback.message.reply(
                    f"🔢 <b>#{job_id}</b> ni qaysi kodga yuklaymiz?\n\n"
                    f"Navbatdagi tartib kodi: <code>{next_code}</code>\n"
                    "Kodni yozib yuboring:\n"
                    "• <code>1035</code> — @UzKinoMov1eBot ga 1035-kodga yuklab, kanalga post qiladi\n"
                    "• <code>1035 kanalsiz</code> — faqat botga yuklaydi (kanalga joylamaydi)\n"
                    "• <code>1035 1080p</code> — 1035-kodga 1080p sifatda yuklaydi"
                )
            return

        await db.update_job(job_id, status="processing")
        await callback.answer("Jarayon boshlandi, kuting...", show_alert=False)
        if callback.message:
            await callback.message.edit_reply_markup(reply_markup=None)

        try:
            asil_results = json.loads(job.asilmedia_json).get("results", []) if job.asilmedia_json else []
            if action == "all_episodes":
                chat_id = callback.message.chat.id if callback.message else user_id
                if callback.message:
                    await callback.message.reply(
                        "📺 Serialning mavjud barcha qismlari yuklanmoqda (kunlik 30 ta limit doirasida). Kuting..."
                    )
                movie, ep_count, stop_reason = await pipeline.publish_all_series_from_job(
                    job_id,
                    result_index=0 if asil_results else None,
                    post_to_channel=True,
                    progress_chat_id=chat_id,
                )
                if callback.message:
                    note = f"\nℹ️ Sabab: {html.escape(stop_reason)}" if stop_reason else ""
                    await callback.message.reply(
                        f"✅ <b>Serial yuklandi va kanalga joylandi!</b>\n"
                        f"🎬 {html.escape(movie.title)}\n"
                        f"📺 Yuklangan qismlar: <b>{ep_count} ta</b>\n"
                        f"🔢 Kod: <code>{movie.code}</code>{note}"
                    )
                return

            if action == "approve":
                idx = int(parts[3])
                movie = await pipeline.publish_from_job(job_id, result_index=idx)
            elif action == "botonly":
                movie = await pipeline.publish_from_job(
                    job_id,
                    result_index=0 if asil_results else None,
                    use_bot_query_fallback=not bool(asil_results),
                    post_to_channel=False,
                )
            elif action == "botquery":
                movie = await pipeline.publish_from_job(job_id, use_bot_query_fallback=True)
            elif action == "cliponly":
                movie = await pipeline.publish_from_job(job_id, clip_only=True)
            else:
                await db.update_job(job_id, status="awaiting_approval")
                return

            if callback.message:
                if movie and action == "botonly":
                    await callback.message.reply(
                        f"✅ <b>Faqat @{html.escape(pipeline.channel_bot_username)} ga yuklandi (kanalsiz)!</b>\n"
                        f"🎬 {html.escape(movie.title)}\n"
                        f"🔢 Kod: <code>{movie.code}</code>"
                    )
                elif movie:
                    await callback.message.reply(
                        f"✅ <b>@{html.escape(pipeline.channel_bot_username)} ga va kanalga joylandi!</b>\n"
                        f"🎬 {html.escape(movie.title)}\n"
                        f"🔢 Kod: <code>{movie.code}</code>"
                    )
                else:
                    await callback.message.reply("✅ Lavha kanalga joylandi (to'liq kinosiz).")
        except Exception as exc:
            await db.update_job(job_id, status="awaiting_approval", error_message=str(exc))
            logger.exception("Admin action %s failed for job #%s", action, job_id)
            if callback.message:
                await callback.message.reply(
                    f"❌ Xatolik yuz berdi:\n<code>{html.escape(str(exc))}</code>"
                )

    @router.callback_query(F.data.startswith("movie:"))
    async def on_movie_pick(callback: CallbackQuery) -> None:
        code = (callback.data or "").split(":", 1)[1]
        movie = await db.get_movie_by_code(code)
        if movie is None:
            await callback.answer("Kino topilmadi", show_alert=True)
            return
        await callback.answer()
        if callback.message:
            await _send_movie_or_episodes_to_user(callback.message, db, movie, pipeline.channel_bot_username)

    @router.message(F.chat.type == "private", F.text)
    async def on_private_text(message: Message) -> None:
        text = (message.text or "").strip()
        if not text or text.startswith("/"):
            return

        user_id = message.from_user.id if message.from_user else None
        if user_id is not None and user_id in pending_admin_input and await is_admin(user_id):
            mode, job_id = pending_admin_input.pop(user_id)
            if mode == "manualname":
                try:
                    identification, results = await pipeline.assign_manual_name_to_job(job_id, text)
                    await pipeline.send_admin_review(job_id, identification, results)
                except Exception as exc:
                    await message.answer(f"❌ Xatolik: <code>{html.escape(str(exc))}</code>")
                return

            if mode == "requery":
                try:
                    identification, results = await pipeline.requery_asilmedia(job_id, text)
                    search_url = pipeline.asilmedia.build_search_url(text)
                    next_code = await db.get_next_sequential_code(settings.next_movie_code)
                    caption = build_admin_review_text(job_id, identification, results, search_url, next_code=next_code)
                    keyboard = build_admin_review_keyboard(job_id, results)
                    await message.answer(caption, reply_markup=keyboard, disable_web_page_preview=True)
                except Exception as exc:
                    await message.answer(f"❌ Qayta qidirishda xatolik: <code>{html.escape(str(exc))}</code>")
                return

            if mode == "customcode":
                tokens = text.split()
                code_token = next((tok for tok in tokens if tok.isdigit()), None)
                if code_token is None:
                    pending_admin_input[user_id] = ("customcode", job_id)
                    await message.answer("⚠️ Iltimos, raqamli kod kiriting (masalan: <code>1035</code>).")
                    return
                chosen_code = int(code_token)
                post_to_channel = "kanalsiz" not in text.lower()
                remaining_text = " ".join(
                    tok for tok in tokens if tok != code_token and tok.lower() != "kanalsiz"
                )
                opts = (
                    parse_download_options(remaining_text, default_quality=pipeline.preferred_quality)
                    if remaining_text
                    else None
                )
                job = await db.get_job(job_id)
                if job is None:
                    await message.answer("⚠️ Topshiriq topilmadi.")
                    return
                asil_results = json.loads(job.asilmedia_json).get("results", []) if job.asilmedia_json else []
                await db.update_job(job_id, status="processing")
                await message.answer(
                    f"⏳ <code>{chosen_code}</code>-kodga @{html.escape(pipeline.channel_bot_username)} orqali yuklanmoqda..."
                )
                try:
                    movie = await pipeline.publish_from_job(
                        job_id,
                        result_index=0 if asil_results else None,
                        use_bot_query_fallback=not bool(asil_results),
                        options=opts,
                        custom_code=chosen_code,
                        post_to_channel=post_to_channel,
                    )
                    if movie:
                        dest_note = (
                            f"@{html.escape(pipeline.channel_bot_username)} ga (kanalsiz)"
                            if not post_to_channel
                            else f"@{html.escape(pipeline.channel_bot_username)} ga va kanalga"
                        )
                        await message.answer(
                            f"✅ <b>{dest_note} yuklandi!</b>\n"
                            f"🎬 {html.escape(movie.title)}\n"
                            f"🔢 Kod: <code>{movie.code}</code>"
                        )
                except Exception as exc:
                    await db.update_job(job_id, status="awaiting_approval", error_message=str(exc))
                    await message.answer(f"❌ Xatolik yuz berdi:\n<code>{html.escape(str(exc))}</code>")
                return

            if mode == "options":
                job = await db.get_job(job_id)
                if job is None:
                    await message.answer("⚠️ Topshiriq topilmadi.")
                    return
                opts = parse_download_options(text, default_quality=pipeline.preferred_quality)
                asil_results = json.loads(job.asilmedia_json).get("results", []) if job.asilmedia_json else []
                await db.update_job(job_id, status="processing")
                await message.answer(
                    f"⏳ Yuklanmoqda: <b>{opts.season}-fasl, {opts.episode_start}"
                    + (f"-{opts.episode_end}" if opts.episode_end > opts.episode_start else "")
                    + f"-qism ({opts.quality})</b>..."
                )
                try:
                    movie = await pipeline.publish_from_job(
                        job_id,
                        result_index=0 if asil_results else None,
                        use_bot_query_fallback=not bool(asil_results),
                        options=opts,
                    )
                    if movie:
                        await message.answer(
                            f"✅ <b>@{html.escape(pipeline.channel_bot_username)} ga va kanalga joylandi!</b>\n"
                            f"🎬 {html.escape(movie.title)}\n"
                            f"🔢 Kod: <code>{movie.code}</code>"
                        )
                except Exception as exc:
                    await db.update_job(job_id, status="awaiting_approval", error_message=str(exc))
                    await message.answer(f"❌ Xatolik yuz berdi:\n<code>{html.escape(str(exc))}</code>")
                return

        if text.isdigit():
            movie = await db.get_movie_by_code(text)
            if movie is not None:
                await _send_movie_or_episodes_to_user(message, db, movie, pipeline.channel_bot_username)
                return

        if user_id is not None and await is_admin(user_id):
            await message.answer(f"🔎 <b>{html.escape(text)}</b> bo'yicha Asilmediadan qidirilmoqda...")
            job_id, identification, results = await pipeline.create_manual_search_job(
                admin_id=user_id,
                movie_name=text,
            )
            search_url = pipeline.asilmedia.build_search_url(text)
            next_code = await db.get_next_sequential_code(settings.next_movie_code)
            caption = build_admin_review_text(job_id, identification, results, search_url, next_code=next_code)
            keyboard = build_admin_review_keyboard(job_id, results)
            await message.answer(caption, reply_markup=keyboard, disable_web_page_preview=True)
            return

        matches = await db.search_movies(text, limit=8)
        if not matches:
            await message.answer("😔 Afsuski, bazada bunday kino topilmadi.")
            return

        if len(matches) == 1:
            await _send_movie_or_episodes_to_user(message, db, matches[0], pipeline.channel_bot_username)
            return

        buttons = [
            [InlineKeyboardButton(text=f"🎬 {m.title}", callback_data=f"movie:{m.code}")]
            for m in matches
        ]
        await message.answer(
            "🔎 Topilgan kinolar:",
            reply_markup=InlineKeyboardMarkup(inline_keyboard=buttons),
        )

    return router
