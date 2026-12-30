from __future__ import annotations

import asyncio
import html
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone

from src.recommender import Profile, RecommenderService
from src.recommender_store import RecommenderStore
from aiogram import Bot, F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import (
    BotCommand,
    BotCommandScopeChat,
    BotCommandScopeDefault,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    Message,
    ReplyKeyboardMarkup,
    ReplyKeyboardRemove,
)
from telethon import TelegramClient
from telethon.errors import (
    PhoneCodeExpiredError,
    PhoneCodeInvalidError,
    SessionPasswordNeededError,
)
from telethon.sessions import StringSession

from src.asilmedia_client import AsilmediaSearchResult
from src.config import Settings
from src.db import Database, MovieEpisodeRecord, MovieRecord
from src.pipeline import (
    MAX_BOT_API_DOWNLOAD_BYTES,
    MoviePipeline,
    build_admin_review_keyboard,
    build_admin_review_text,
    is_rate_limit_error,
    is_unavailable_error,
    parse_download_options,
)
from src.userbot_client import UserbotPool
from src.version import __version__

logger = logging.getLogger(__name__)

USER_COMMANDS = [
    BotCommand(command="start", description="Botni ishga tushirish va qo'llanma"),
    BotCommand(command="tavsiya", description="Didga mos kino tavsiya"),
]

ADMIN_COMMANDS = [
    BotCommand(command="start", description="Admin qo'llanmasi"),
    BotCommand(command="search", description="Kinoni nom bilan qidirish"),
    BotCommand(command="connect", description="Telegram akkaunt bog'lash (limit uchun)"),
    BotCommand(command="accounts", description="Ulangan akkauntlar va limit holati"),
    BotCommand(command="delaccount", description="Ulangan akkauntni uzish"),
    BotCommand(command="mode", description="Rejimni almashtirish (hybrid/auto)"),
    BotCommand(command="quality", description="Standart sifat (720p/1080p)"),
    BotCommand(command="setcode", description="Navbatdagi kino kodini o'rnatish"),
    BotCommand(command="addadmin", description="Yangi admin qo'shish"),
    BotCommand(command="deladmin", description="Adminni o'chirish"),
    BotCommand(command="admins", description="Adminlar ro'yxati"),
    BotCommand(command="stats", description="Statistika va kunlik limit"),
    BotCommand(command="enrich", description="Bo'sh kino meta ma'lumotlarini Gemini bilan to'ldirish"),
    BotCommand(command="updateupload", description="Public botga yuklash usulini yangilash (o'rganish)"),
    BotCommand(command="cancel", description="Joriy amalni bekor qilish"),
]


@dataclass
class ConnectFlowState:
    step: str  # "phone" | "code" | "password"
    phone: str = ""
    phone_code_hash: str = ""
    client: TelegramClient | None = None


async def sync_bot_commands(bot: Bot, settings: Settings, db: Database) -> None:
    try:
        await bot.set_my_commands(USER_COMMANDS, scope=BotCommandScopeDefault())
    except Exception as exc:
        logger.warning("Failed setting default bot commands: %s", exc)

    for admin_id in await db.get_all_admin_ids(settings.admin_ids):
        try:
            await bot.set_my_commands(ADMIN_COMMANDS, scope=BotCommandScopeChat(chat_id=admin_id))
        except Exception as exc:
            logger.debug("Could not set admin commands for %s: %s", admin_id, exc)


def _extract_video_meta(message: Message) -> tuple[str, str, int | None] | None:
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
    pending_admin_input: dict[int, tuple[str, int]] = {}
    pending_connect: dict[int, ConnectFlowState] = {}
    pending_user_search: set[int] = set()
    channel_url_cache: dict[str, str] = {}
    background_tasks: set[asyncio.Task[None]] = set()

    rec_store = RecommenderStore(settings.db_path)

    async def _notify_admins(text: str, _rows: list) -> None:
        for admin_id in await db.get_all_admin_ids(settings.admin_ids):
            try:
                await pipeline.bot.send_message(admin_id, text)
            except Exception:
                pass

    rec_service = RecommenderService(
        settings=settings,
        pipeline=pipeline,
        store=rec_store,
        notify_admins=_notify_admins,
    )

    # user_id -> session holati (xotira + DB)
    # {q_index, selected: set, profile: dict, questions: list, message_id}
    rec_state: dict[int, dict] = {}

    async def is_admin(user_id: int | None) -> bool:
        if user_id is None:
            return False
        return user_id in await db.get_all_admin_ids(settings.admin_ids)

    async def _start_recommend_flow(message: Message, user_id: int) -> None:
        ok, err, session = await rec_service.start_session(user_id)
        if not ok:
            await message.answer(err)
            return
        questions = await rec_service.get_questions_for_session(session or {})
        state = {
            "q_index": 0,
            "selected": set(),
            "profile": Profile().to_dict(),
            "questions": questions,
        }
        rec_state[user_id] = state
        q = questions[0]
        total = len(questions)
        text = rec_service.format_question_text(q, q_index=0, total=total)
        kb = rec_service.build_question_keyboard(q, set(), q_index=0, total=total)
        await message.answer(text, reply_markup=kb)

    async def _show_question(callback: CallbackQuery, user_id: int) -> None:
        state = rec_state.get(user_id)
        if not state or not callback.message:
            await callback.answer("Sessiya tugagan. /tavsiya bosing.", show_alert=True)
            return
        questions = state["questions"]
        qi = state["q_index"]
        if qi >= len(questions):
            await _finish_recommend(callback, user_id)
            return
        q = questions[qi]
        selected = state.get("selected") or set()
        total = len(questions)
        text = rec_service.format_question_text(q, q_index=qi, total=total)
        kb = rec_service.build_question_keyboard(q, selected, q_index=qi, total=total)
        try:
            await callback.message.edit_text(text, reply_markup=kb)
        except Exception:
            await callback.message.answer(text, reply_markup=kb)

    async def _finish_recommend(callback: CallbackQuery, user_id: int) -> None:
        state = rec_state.pop(user_id, None)
        if not state:
            await callback.answer("Sessiya yo‘q", show_alert=True)
            return
        profile = Profile.from_dict(state.get("profile"))
        await callback.answer("Qidirilmoqda...")
        items = await rec_service.rank_catalog(profile)
        bot_username = pipeline.channel_bot_username
        text, kb = rec_service.format_results(items, bot_username)
        # so‘rov uchun profilni vaqtincha saqlab qo‘yamiz
        if not items:
            rec_state[user_id] = {
                "q_index": -1,
                "selected": set(),
                "profile": profile.to_dict(),
                "questions": [],
                "awaiting_request": True,
            }
        if callback.message:
            try:
                await callback.message.edit_text(text, reply_markup=kb)
            except Exception:
                await callback.message.answer(text, reply_markup=kb)

    async def _reply_publish_error(target: Message, job_id: int, exc: Exception) -> None:
        extra = ""
        if is_rate_limit_error(exc):
            extra = (
                "\n\n⏳ Asilmedia boti vaqtincha cheklov qo'ydi («biroz sekinroq»). "
                "1–2 daqiqa kutib, natijani qayta tanlang."
            )
        elif is_unavailable_error(exc):
            link: str | None = None
            try:
                link = await pipeline.send_uzbek_link_for_job(job_id)
            except Exception as link_exc:
                logger.warning("Uzbek link search failed for job #%s: %s", job_id, link_exc)
            if link:
                extra = f"\n\n🌐 Asilmedia boti kinoni bermadi. O'zbekcha havola guruhga yuborildi:\n{html.escape(link)}"
            else:
                extra = (
                    "\n\nℹ️ Asilmedia boti bu kinoni bermadi. Boshqa natijani tanlang "
                    "yoki «🌐 Boshqa kino» tugmasini bosing."
                )
        keyboard = None
        try:
            job = await db.get_job(job_id)
            raw = json.loads(job.asilmedia_json).get("results", []) if job and job.asilmedia_json else []
            keyboard = build_admin_review_keyboard(job_id, [AsilmediaSearchResult(**r) for r in raw])
        except Exception as kb_exc:
            logger.warning("Could not rebuild review keyboard for job #%s: %s", job_id, kb_exc)
        await target.reply(
            f"❌ Xatolik yuz berdi:\n<code>{html.escape(str(exc)[:600])}</code>{extra}",
            reply_markup=keyboard,
        )

    async def _cleanup_connect(user_id: int) -> None:
        state = pending_connect.pop(user_id, None)
        if state and state.client is not None:
            try:
                await state.client.disconnect()
            except Exception:
                pass

    async def _finalize_connect(message: Message, user_id: int, state: ConnectFlowState) -> None:
        assert state.client is not None
        me = await state.client.get_me()
        username = getattr(me, "username", None)
        label = f"@{username}" if username else (getattr(me, "first_name", None) or state.phone)
        session_str = StringSession.save(state.client.session)
        await state.client.disconnect()
        pending_connect.pop(user_id, None)

        record = await db.add_userbot_account(
            owner_admin_id=user_id,
            phone=state.phone,
            label=label,
            string_session=session_str,
        )
        if isinstance(pipeline.userbot, UserbotPool):
            await pipeline.userbot.add_runtime_account(record)

        await message.answer(
            f"✅ <b>Akkaunt muvaffaqiyatli bog'landi!</b>\n"
            f"👤 Akkaunt: <b>{html.escape(label)}</b> (ID: <code>{record.id}</code>)\n"
            "🚀 Endi 1-akkaunt Asilmedia limitiga yetsa, bot avtomatik ushbu akkauntga o'tadi.",
            reply_markup=ReplyKeyboardRemove(),
        )

    async def _channel_url(bot: Bot) -> str | None:
        if "url" in channel_url_cache:
            return channel_url_cache["url"]
        try:
            chat = await bot.get_chat(settings.target_channel_id)
            if chat.username:
                url = f"https://t.me/{chat.username}"
            else:
                url = chat.invite_link or await bot.export_chat_invite_link(chat.id)
            channel_url_cache["url"] = url
            return url
        except Exception as exc:
            logger.warning("Could not resolve channel link: %s", exc)
            return None

    async def _info_keyboard(bot: Bot, movie_code: str | None) -> InlineKeyboardMarkup:
        kino_bot = pipeline.channel_bot_username
        rows: list[list[InlineKeyboardButton]] = []
        if movie_code:
            rows.append([
                InlineKeyboardButton(
                    text="🎬 Kinoni olish",
                    url=f"https://t.me/{kino_bot}?start={movie_code}",
                )
            ])
        rows.append([InlineKeyboardButton(text="🤖 Kino botimiz", url=f"https://t.me/{kino_bot}")])
        channel_url = await _channel_url(bot)
        if channel_url:
            rows.append([InlineKeyboardButton(text="📢 Kanalimiz", url=channel_url)])
        return InlineKeyboardMarkup(inline_keyboard=rows)

    async def _deliver_asilmedia_result(message: Message, user_id: int, job_id: int, idx: int) -> None:
        try:
            movie = await pipeline.publish_from_job(job_id, result_index=idx, post_to_channel=False)
        except Exception as exc:
            if is_rate_limit_error(exc):
                text = "⏳ Asilmedia boti hozir band. 1–2 daqiqadan so'ng qayta urinib ko'ring."
            elif is_unavailable_error(exc):
                text = "😔 Asilmedia boti bu kinoni bermadi."
            else:
                logger.exception("User delivery failed for job #%s", job_id)
                text = "⚠️ Kinoni yuklashda xatolik yuz berdi."
            await message.answer(text, reply_markup=await _info_keyboard(message.bot, None))
            return
        if movie is None:
            await message.answer(
                "😔 Kinoni yuklab bo'lmadi.",
                reply_markup=await _info_keyboard(message.bot, None),
            )
            return
        await message.answer(
            f"✅ <b>{html.escape(movie.title)}</b> @{html.escape(pipeline.channel_bot_username)} ga yuklandi.\n"
            f"🔢 Kodi: <code>{movie.code}</code>\n"
            "Kinoni olish uchun quyidagi tugmani bosing.",
            reply_markup=await _info_keyboard(message.bot, movie.code),
        )

    async def _asilmedia_user_search(message: Message, user_id: int, query: str) -> None:
        await message.answer("🔍 Asilmediadan qidirilmoqda...")
        try:
            job_id, identification, results = await pipeline.create_manual_search_job(
                admin_id=user_id,
                movie_name=query,
            )
        except Exception:
            logger.exception("User Asilmedia search failed for %r", query)
            await message.answer("⚠️ Qidiruvda xatolik. Keyinroq urinib ko'ring.")
            return
        if not results:
            await message.answer(
                "😔 Afsuski, bu kino topilmadi.",
                reply_markup=await _info_keyboard(message.bot, None),
            )
            return
        exact = [i for i, r in enumerate(results) if pipeline._is_exact(identification, r)]
        if exact:
            await _deliver_asilmedia_result(message, user_id, job_id, exact[0])
            return
        rows = [
            [InlineKeyboardButton(
                text=f"🎬 {r.title[:48]}" + (f" ({r.year})" if r.year else ""),
                callback_data=f"upick:{job_id}:{i}",
            )]
            for i, r in enumerate(results[:6])
        ]
        await message.answer(
            "🔎 Aniq mos kino topilmadi. Variantni tanlang:",
            reply_markup=InlineKeyboardMarkup(inline_keyboard=rows),
        )

    async def _user_movie_search(message: Message, user_id: int, query: str) -> None:
        matches = await db.search_movies(query, limit=8)
        if not matches:
            await _asilmedia_user_search(message, user_id, query)
            return
        if len(matches) == 1:
            movie = matches[0]
            await message.answer(
                f"🎬 <b>{html.escape(movie.title)}</b>\n🔢 Kodi: <code>{movie.code}</code>\n"
                "Kinoni olish uchun quyidagi tugmani bosing.",
                reply_markup=await _info_keyboard(message.bot, movie.code),
            )
            return
        rows = [
            [InlineKeyboardButton(
                text=f"🎬 {m.title[:48]}",
                url=f"https://t.me/{pipeline.channel_bot_username}?start={m.code}",
            )]
            for m in matches
        ]
        info = await _info_keyboard(message.bot, None)
        await message.answer(
            "🔎 Topilgan kinolar:",
            reply_markup=InlineKeyboardMarkup(inline_keyboard=rows + info.inline_keyboard),
        )

    async def _user_video_search(message: Message, user_id: int, file_id: str, file_size: int | None) -> None:
        if file_size is not None and file_size > MAX_BOT_API_DOWNLOAD_BYTES:
            await message.answer("⚠️ Video juda katta. Qisqaroq lavha yuboring yoki kino nomini yozing.")
            return
        await message.answer("🔍 Lavha tahlil qilinmoqda...")
        temp_file = settings.temp_dir / f"user_clip_{user_id}_{message.message_id}.mp4"
        try:
            await message.bot.download(file=file_id, destination=temp_file)
            identification = await pipeline.gemini.identify_movie(temp_file)
        except Exception:
            logger.exception("User video identification failed")
            await message.answer("⚠️ Lavhani tahlil qilishda xatolik. Kino nomini yozib qidiring.")
            return
        finally:
            if temp_file.exists():
                try:
                    temp_file.unlink()
                except OSError:
                    pass
        title = next(
            (
                v.strip()
                for v in (identification.title_uz, identification.title_en, identification.title_ru)
                if v and v.strip()
            ),
            "",
        )
        if not identification.is_movie_clip or not title:
            await message.answer("⚠️ Lavhadan kinoni aniqlab bo'lmadi. Kino nomini yozib qidiring.")
            return
        await message.answer(f"🎬 Aniqlandi: <b>{html.escape(title)}</b>")
        await _user_movie_search(message, user_id, title)

    @router.message(F.chat.id == settings.discussion_group_id, F.video | F.animation | F.document)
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
            try:
                await message.reply("ℹ️ Bu lavha avval qayta ishlangan.")
            except Exception:
                pass
            return

        status_msg_id: int | None = None
        try:
            status_msg = await message.reply("🔍 <b>Ushbu videoning kinosi qidirilmoqda...</b>")
            status_msg_id = status_msg.message_id
        except Exception as exc:
            logger.warning("Failed sending group acknowledgment reply: %s", exc)

        logger.info("Queued job #%s from discussion group msg %s", job.id, message.message_id)
        task = asyncio.create_task(
            pipeline.process_incoming_clip(
                job=job,
                file_size=file_size,
                status_message_id=status_msg_id,
            )
        )
        background_tasks.add(task)
        task.add_done_callback(background_tasks.discard)

    @router.message(F.chat.id == settings.discussion_group_id, F.text.regexp(r"^\s*\d+\s*$"))
    async def on_group_code_message(message: Message) -> None:
        code = (message.text or "").strip()
        movie = await db.get_movie_by_code(code)
        if movie is None:
            await message.reply(f"⚠️ <code>{html.escape(code)}</code> kodli kino topilmadi.")
            return
        link = f"https://t.me/{pipeline.channel_bot_username}?start={code}"
        await message.reply(
            f"🎬 <b>{html.escape(movie.title)}</b>\n"
            f"🔢 Kodi: <code>{movie.code}</code>\n\n"
            f"👉 Kinoni olish uchun havola:\n{link}",
            disable_web_page_preview=True,
        )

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
            pool_count = (
                len(await pipeline.userbot.get_pool_status())
                if isinstance(pipeline.userbot, UserbotPool)
                else 1
            )
            await message.answer(
                "👋 <b>Assalomu alaykum, Admin!</b>\n\n"
                "📖 <b>Admin qo'llanmasi:</b>\n"
                "1️⃣ <b>Guruh orqali (AI):</b> Muhokama guruhiga qisqa lavha tashlang — bot guruhga «qidirilmoqda» deb javob beradi va sizga tasdiqlashga yuboradi.\n"
                "2️⃣ <b>Nom yozib yuklash:</b> Menga kino yoki serial nomini yozib yuboring (masalan: <code>Mentalist</code>).\n"
                "3️⃣ <b>Seriallar:</b> Tasdiqlash kartochkasida <b>«📺 Barcha qismlarni yuklash»</b> yoki <b>«⚙️ Fasl / Qism / Sifat»</b> tugmasini bosing.\n"
                f"4️⃣ <b>Asilmedia limiti:</b> Har bir Telegram akkaunt kuniga 12 ta kino/serial oladi. Ulangan akkauntlar: <b>{pool_count} ta</b> (bugun: <b>{daily_used}</b>). Yangi akkaunt bog'lash: /connect\n"
                f"5️⃣ <b>Navbatdagi kod:</b> <code>{next_code}</code>\n\n"
                "🛠 <b>Buyruqlar:</b>\n"
                "• /connect | /accounts | /delaccount — akkaunt\n"
                "• /addadmin | /deladmin | /admins — adminlar\n"
                "• /mode | /quality | /setcode | /search | /stats\n"
                "• /enrich — meta to'ldirish\n"
                "• /updateupload — yuklash usulini o'rganish\n\n"
                f"🤖 Bot versiyasi: <b>v{__version__}</b>"
            )
            return

        kb = ReplyKeyboardMarkup(
            keyboard=[[KeyboardButton(text="🔍 Kino qidirish"), KeyboardButton(text="🎯 Kino tavsiya")]],
            resize_keyboard=True,
        )
        await message.answer(
            "👋 <b>Assalomu alaykum! Kino botga xush kelibsiz.</b>\n\n"
            "📖 <b>Botdan foydalanish qo'llanmasi:</b>\n"
            "1️⃣ Kanaldagi kino yoki serial postlari ostidagi <b>«🎬 Tomosha qilish»</b> tugmasini bosing.\n"
            "2️⃣ Yoki shu yerga kino <b>kodini</b> (masalan: <code>1032</code>) yozib yuboring.\n"
            "3️⃣ Yoki kino <b>nomini</b> yozib bazadan qidiring.\n"
            "4️⃣ Serial bo'lsa, chiqqan tugmalar orqali kerakli <b>fasl va qismni</b> tanlang.\n"
            "5️⃣ <b>🎯 Kino tavsiya</b> — didingizga mos film tanlab beramiz.\n"
            "6️⃣ <b>🔍 Kino qidirish</b> — tugmani bosing va kino nomini yozing.\n\n"
            f"🤖 Bot versiyasi: <b>v{__version__}</b>",
            reply_markup=kb,
        )

    @router.message(Command("tavsiya"), F.chat.type == "private")
    async def on_tavsiya(message: Message) -> None:
        user_id = message.from_user.id if message.from_user else None
        if user_id is None:
            return
        await _start_recommend_flow(message, user_id)

    @router.message(Command("cancel"), F.chat.type == "private")
    async def on_cancel(message: Message) -> None:
        user_id = message.from_user.id if message.from_user else None
        if user_id is None:
            return
        had_state = (
            (user_id in pending_connect)
            or (user_id in pending_admin_input)
            or (user_id in rec_state)
            or (user_id in pending_user_search)
        )
        pending_user_search.discard(user_id)
        await _cleanup_connect(user_id)
        pending_admin_input.pop(user_id, None)
        rec_state.pop(user_id, None)
        if had_state:
            await message.answer("❌ Amal bekor qilindi.", reply_markup=ReplyKeyboardRemove())
        else:
            await message.answer("ℹ️ Bekor qilinadigan faol jarayon yo'q.", reply_markup=ReplyKeyboardRemove())

    # ── Tavsiya callback’lari ──────────────────────────────────────
    @router.callback_query(F.data.startswith("rec:"))
    async def on_rec_callback(callback: CallbackQuery) -> None:
        user_id = callback.from_user.id if callback.from_user else None
        if user_id is None:
            await callback.answer()
            return
        data = callback.data or ""
        parts = data.split(":")

        if data == "rec:cancel":
            rec_state.pop(user_id, None)
            await callback.answer("Bekor qilindi")
            if callback.message:
                try:
                    await callback.message.edit_text("❌ Tavsiya bekor qilindi.")
                except Exception:
                    pass
            return

        if data == "rec:restart":
            await callback.answer()
            if callback.message:
                await _start_recommend_flow(callback.message, user_id)
            return

        if data == "rec:finish":
            await _finish_recommend(callback, user_id)
            return

        if data == "rec:request":
            state = rec_state.get(user_id)
            profile = Profile.from_dict((state or {}).get("profile"))
            try:
                req_id = await rec_service.create_admin_request(user_id, profile)
                await callback.answer("So‘rov yuborildi")
                if callback.message:
                    await callback.message.edit_text(
                        f"✅ So‘rovingiz qabul qilindi (№{req_id}).\n"
                        "Kino yuklangach xabar beramiz."
                    )
                rec_state.pop(user_id, None)
            except Exception as exc:
                logger.exception("rec request failed")
                await callback.answer("Xato", show_alert=True)
                if callback.message:
                    await callback.message.answer(
                        f"⚠️ So‘rov yuborilmadi: <code>{html.escape(str(exc)[:150])}</code>"
                    )
            return

        if len(parts) >= 3 and parts[1] == "next":
            state = rec_state.get(user_id)
            if not state:
                await callback.answer("Sessiya tugagan", show_alert=True)
                return
            qi = int(parts[2])
            questions = state["questions"]
            if qi != state["q_index"] or qi >= len(questions):
                await callback.answer()
                return
            q = questions[qi]
            selected = list(state.get("selected") or [])
            if not selected and q.get("multi"):
                await callback.answer("Kamida bittasini tanlang", show_alert=True)
                return
            profile = Profile.from_dict(state.get("profile"))
            profile = rec_service.apply_answer(profile, q, selected)
            state["profile"] = profile.to_dict()
            state["q_index"] = qi + 1
            state["selected"] = set()
            await callback.answer()
            await _show_question(callback, user_id)
            return

        if len(parts) >= 4 and parts[1] == "ans":
            state = rec_state.get(user_id)
            if not state:
                await callback.answer("Sessiya tugagan. /tavsiya", show_alert=True)
                return
            qi = int(parts[2])
            oid = parts[3]
            if qi != state["q_index"]:
                await callback.answer()
                return
            questions = state["questions"]
            if qi >= len(questions):
                await callback.answer()
                return
            q = questions[qi]
            selected: set = state.setdefault("selected", set())
            if q.get("multi"):
                if oid in selected:
                    selected.discard(oid)
                else:
                    selected.add(oid)
                state["selected"] = selected
                await callback.answer()
                await _show_question(callback, user_id)
            else:
                selected = {oid}
                state["selected"] = selected
                profile = Profile.from_dict(state.get("profile"))
                profile = rec_service.apply_answer(profile, q, [oid])
                state["profile"] = profile.to_dict()
                state["q_index"] = qi + 1
                state["selected"] = set()
                await callback.answer()
                await _show_question(callback, user_id)
            return

        await callback.answer()

    @router.message(Command("connect"), F.chat.type == "private")
    async def on_connect(message: Message) -> None:
        user_id = message.from_user.id if message.from_user else None
        if not await is_admin(user_id):
            return
        assert user_id is not None
        await _cleanup_connect(user_id)
        pending_connect[user_id] = ConnectFlowState(step="phone")
        kb = ReplyKeyboardMarkup(
            keyboard=[[KeyboardButton(text="📱 Telefon raqamni yuborish", request_contact=True)]],
            resize_keyboard=True,
            one_time_keyboard=True,
        )
        await message.answer(
            "🔗 <b>Asilmedia limiti uchun Telegram akkaunt bog'lash</b>\n\n"
            "Telefon raqamingizni xalqaro formatda yuboring (masalan: <code>+998901234567</code>) "
            "yoki pastdagi tugmani bosing.\n\n"
            "Bekor qilish: /cancel",
            reply_markup=kb,
        )

    @router.message(Command("accounts"), F.chat.type == "private")
    async def on_accounts(message: Message) -> None:
        if not await is_admin(message.from_user.id if message.from_user else None):
            return
        if not isinstance(pipeline.userbot, UserbotPool):
            await message.answer("ℹ️ Hozir faqat bitta asosiy akkaunt ulangan.")
            return
        rows = await pipeline.userbot.get_pool_status()
        now = datetime.now(timezone.utc)
        lines = ["👥 <b>Ulangan Userbot akkauntlari (Asilmedia limiti uchun):</b>", ""]
        for r in rows:
            status_str = "🟢 Faol"
            if r.get("cooldown_until"):
                try:
                    rem = int((datetime.fromisoformat(r["cooldown_until"]) - now).total_seconds())
                    mins = max(1, rem // 60)
                    status_str = f"⏳ Limitda ({mins // 60} soat {mins % 60} daqiqa qoldi)"
                except ValueError:
                    status_str = "⏳ Limitda"
            id_tag = f"ID: <code>{r['id']}</code> | " if r.get("id") is not None else ""
            used_tag = f" | Bugun: {r.get('daily_count', 0)}" if r.get("id") is not None else ""
            lines.append(f"• {id_tag}<b>{html.escape(r['label'])}</b> — {status_str}{used_tag}")
        lines.append("\n➕ Yangi akkaunt qo'shish: /connect")
        lines.append("🗑 Akkauntni uzish: <code>/delaccount ID</code>")
        await message.answer("\n".join(lines))

    @router.message(Command("delaccount"), F.chat.type == "private")
    async def on_delaccount(message: Message) -> None:
        if not await is_admin(message.from_user.id if message.from_user else None):
            return
        parts = (message.text or "").split(maxsplit=1)
        if len(parts) < 2 or not parts[1].strip().isdigit():
            await message.answer("Foydalanish: <code>/delaccount 1</code> (ID ni /accounts dan ko'ring)")
            return
        acc_id = int(parts[1].strip())
        removed = await db.remove_userbot_account(acc_id)
        if isinstance(pipeline.userbot, UserbotPool):
            await pipeline.userbot.remove_runtime_account(acc_id)
        if removed:
            await message.answer(f"🗑 Akkaunt (ID: <code>{acc_id}</code>) uzildi.")
        else:
            await message.answer(f"⚠️ ID <code>{acc_id}</code> topilmadi.")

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
            await sync_bot_commands(message.bot, settings, db)
            await message.answer(f"✅ Yangi admin qo'shildi: <code>{target_id}</code>")
            try:
                await message.bot.send_message(
                    chat_id=target_id,
                    text=(
                        "🎉 Sizga admin huquqi berildi!\n"
                        "• Qo'llanma uchun /start bosing\n"
                        "• O'z Telegram akkauntingizni bog'lab limitni oshirish uchun /connect bosing"
                    ),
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
            try:
                await message.bot.set_my_commands(USER_COMMANDS, scope=BotCommandScopeChat(chat_id=target_id))
            except Exception:
                pass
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
        pool_count = (
            len(await pipeline.userbot.get_pool_status())
            if isinstance(pipeline.userbot, UserbotPool)
            else 1
        )
        await message.answer(
            "📊 <b>Bot statistikasi:</b>\n"
            f"🎬 Bazadagi kinolar: <b>{stats['movies']}</b>\n"
            f"📥 Jami lavhalar: <b>{stats['jobs_total']}</b>\n"
            f"✅ Kanalga joylanganlar: <b>{stats['jobs_published']}</b>\n"
            f"👥 Ulangan akkauntlar: <b>{pool_count} ta</b> (~{pool_count * 12}/kun)\n"
            f"📅 Bugun jami olingan: <b>{daily_used}</b>\n"
            f"🔢 Keyingi kod: <code>{next_code}</code>\n"
            f"🤖 Versiya: <b>v{__version__}</b>"
        )

    @router.message(Command("enrich"), F.chat.type == "private")
    async def on_enrich(message: Message) -> None:
        if not await is_admin(message.from_user.id if message.from_user else None):
            return
        status = await message.answer("🔄 Metadata to‘ldirish boshlandi (har partiya 10 ta)...")
        rec = RecommenderService(
            settings=settings,
            pipeline=pipeline,
            store=rec_store,
            notify_admins=lambda _t, _r: asyncio.sleep(0),
        )

        async def progress(done: int, remaining: int) -> None:
            try:
                await status.edit_text(
                    f"🔄 To‘ldirildi: <b>{done}</b> · Qoldi: <b>{remaining}</b>"
                )
            except Exception:
                pass

        try:
            done, remaining = await rec.enrich(batches=5, batch_size=10, progress=progress)
            await status.edit_text(
                f"✅ Tugadi. Yangilandi: <b>{done}</b> · Hali bo‘sh: <b>{remaining}</b>"
            )
        except Exception as exc:
            logger.exception("enrich xato")
            await status.edit_text(f"⚠️ Xato: <code>{html.escape(str(exc)[:200])}</code>")

    @router.message(Command("updateupload"), F.chat.type == "private")
    async def on_update_upload(message: Message) -> None:
        if not await is_admin(message.from_user.id if message.from_user else None):
            return
        await message.answer(
            "🔄 <b>Public botdagi yuklash usuli o'rganilmoqda...</b>\n"
            "Userbot botga buyruqlar yuborib, javoblarini Gemini'ga ko'rsatadi (kino va serial uchun alohida). "
            "Bu 1–4 daqiqa olishi mumkin. Hech narsa yuklanmaydi."
        )
        try:
            learned = await pipeline.learn_public_upload()
        except Exception as exc:
            logger.exception("learn_public_upload failed")
            await message.answer(f"❌ O'rganib bo'lmadi:\n<code>{html.escape(str(exc)[:1500])}</code>")
            return
        lines = ["✅ <b>Yuklash usuli yangilandi!</b>", ""]
        titles = {"movie": "🎬 Kino", "series": "📺 Serial"}
        for kind, playbook in learned.items():
            steps = playbook.get("steps") or []
            lines.append(f"<b>{titles.get(kind, kind)}</b> ({len(steps)} qadam)")
            summary = str(playbook.get("summary_uz", "")).strip()
            if summary:
                lines.append(html.escape(summary[:500]))
            lines.append("")
        lines.append("Endi yuklashda shu usuldan foydalaniladi.")
        await message.answer("\n".join(lines))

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
        await message.answer(
            f"🔎 <b>{html.escape(query)}</b> bo'yicha Asilmediadan qidirilmoqda "
            "(topilmasa Google'dan ham qidiriladi)..."
        )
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
            fallback_url=await pipeline.get_fallback_url(job_id),
        )
        keyboard = build_admin_review_keyboard(job_id, results)
        await message.answer(caption, reply_markup=keyboard, disable_web_page_preview=True)

    @router.message(F.chat.type == "private", F.contact)
    async def on_contact(message: Message) -> None:
        user_id = message.from_user.id if message.from_user else None
        if user_id is None or user_id not in pending_connect:
            return
        state = pending_connect[user_id]
        if state.step != "phone" or message.contact is None:
            return
        phone = message.contact.phone_number
        if not phone.startswith("+"):
            phone = f"+{phone}"
        await _send_telethon_login_code(message, user_id, phone, state)

    async def _send_telethon_login_code(
        message: Message, user_id: int, phone: str, state: ConnectFlowState
    ) -> None:
        client = TelegramClient(StringSession(), settings.api_id, settings.api_hash)
        try:
            await client.connect()
            sent = await client.send_code_request(phone)
            state.client = client
            state.phone = phone
            state.phone_code_hash = sent.phone_code_hash
            state.step = "code"
            await message.answer(
                f"📩 <code>{html.escape(phone)}</code> raqamiga Telegram'dan kod yuborildi.\n\n"
                "⚠️ <b>Muhim:</b> Telegram kodni bekor qilmasligi uchun raqamlar orasiga bo'sh joy qo'yib yuboring "
                "(masalan: <code>1 2 3 4 5</code>).",
                reply_markup=ReplyKeyboardRemove(),
            )
        except Exception as exc:
            await client.disconnect()
            pending_connect.pop(user_id, None)
            await message.answer(
                f"❌ Kod yuborishda xatolik: <code>{html.escape(str(exc))}</code>",
                reply_markup=ReplyKeyboardRemove(),
            )

    @router.message(F.chat.type == "private", F.video | F.animation)
    async def on_admin_private_video(message: Message) -> None:
        user_id = message.from_user.id if message.from_user else None
        if not await is_admin(user_id):
            meta_user = _extract_video_meta(message)
            if meta_user is not None and user_id is not None:
                await _user_video_search(message, user_id, meta_user[0], meta_user[2])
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
        status_msg = await message.answer("🔍 <b>Ushbu videoning kinosi qidirilmoqda...</b>")
        task = asyncio.create_task(
            pipeline.process_incoming_clip(
                job=job,
                file_size=file_size,
                status_message_id=status_msg.message_id,
            )
        )
        background_tasks.add(task)
        task.add_done_callback(background_tasks.discard)

    @router.callback_query(F.data.startswith("upick:"))
    async def on_user_asilmedia_pick(callback: CallbackQuery) -> None:
        user_id = callback.from_user.id if callback.from_user else None
        try:
            _, job_id_s, idx_s = (callback.data or "").split(":")
            job_id, idx = int(job_id_s), int(idx_s)
        except ValueError:
            await callback.answer()
            return
        job = await db.get_job(job_id)
        if job is None or user_id is None or job.group_chat_id != user_id or callback.message is None:
            await callback.answer("Sessiya topilmadi. Qaytadan qidiring.", show_alert=True)
            return
        await callback.answer("Yuklanmoqda...")
        await _deliver_asilmedia_result(callback.message, user_id, job_id, idx)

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
                    "• <code>1035</code> — botga yuklab, kanalga post\n"
                    "• <code>1035 kanalsiz</code> — faqat botga\n"
                    "• <code>1035 1080p</code> — 1080p sifatda"
                )
            return

        if action == "otherlink":
            await callback.answer("Google'dan o'zbekcha sahifa qidirilmoqda...", show_alert=False)
            if callback.message:
                await callback.message.reply("🌐 Kinoning o'zbekcha versiyasi Google'dan qidirilmoqda, kuting...")
            try:
                link = await pipeline.send_uzbek_link_for_job(job_id)
            except Exception as exc:
                logger.exception("Uzbek link search failed for job #%s", job_id)
                if callback.message:
                    await callback.message.reply(
                        f"❌ Qidirishda xatolik: <code>{html.escape(str(exc)[:400])}</code>"
                    )
                return
            if link:
                await db.update_job(job_id, status="rejected")
                if callback.message:
                    await callback.message.edit_reply_markup(reply_markup=None)
                    await callback.message.reply(
                        f"✅ O'zbekcha havola guruhga yuborildi:\n🔗 {html.escape(link)}"
                    )
            elif callback.message:
                await callback.message.reply(
                    "😔 Ishonchli o'zbekcha havola topilmadi. Boshqa natijani tanlang yoki "
                    "«✏️ Boshqa nom» bilan qayta qidiring."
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
                        "📺 Serialning mavjud barcha qismlari yuklanmoqda. Kuting..."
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
                await _reply_publish_error(callback.message, job_id, exc)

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

        # Kino tavsiya tugmasi
        if text == "🎯 Kino tavsiya":
            if user_id is None:
                return
            await _start_recommend_flow(message, user_id)
            return

        # Kino qidirish tugmasi
        if text == "🔍 Kino qidirish":
            if user_id is None:
                return
            pending_user_search.add(user_id)
            await message.answer(
                "🔍 Kino nomini yozing (masalan: <code>Mentalist</code>).\nBekor qilish: /cancel"
            )
            return

        if user_id is not None and user_id in pending_user_search:
            pending_user_search.discard(user_id)
            await _user_movie_search(message, user_id, text)
            return

        # Multi-step /connect login flow
        if user_id is not None and user_id in pending_connect:
            state = pending_connect[user_id]
            if state.step == "phone":
                phone = re.sub(r"[^\d+]", "", text)
                if not phone.startswith("+") and len(phone) >= 9:
                    phone = f"+{phone}"
                if len(phone) < 10:
                    await message.answer("⚠️ Telefon raqam noto'g'ri. Masalan: <code>+998901234567</code>")
                    return
                await _send_telethon_login_code(message, user_id, phone, state)
                return

            if state.step == "code":
                assert state.client is not None
                code = re.sub(r"\D", "", text)
                if len(code) < 4:
                    await message.answer("⚠️ Kod kamida 4-5 ta raqamdan iborat bo'lishi kerak (masalan: <code>1 2 3 4 5</code>).")
                    return
                try:
                    await state.client.sign_in(
                        phone=state.phone,
                        code=code,
                        phone_code_hash=state.phone_code_hash,
                    )
                    await _finalize_connect(message, user_id, state)
                except SessionPasswordNeededError:
                    state.step = "password"
                    await message.answer("🔒 Akkauntda 2-bosqichli parol (2FA) yoqilgan. Parolni kiriting:")
                except PhoneCodeInvalidError:
                    await message.answer("❌ Kod noto'g'ri. Qaytadan kiriting (yoki /cancel):")
                except PhoneCodeExpiredError:
                    await _cleanup_connect(user_id)
                    await message.answer("⌛ Kod muddati tugadi. /connect dan qaytadan boshlang.")
                except Exception as exc:
                    await _cleanup_connect(user_id)
                    await message.answer(f"❌ Kirishda xatolik: <code>{html.escape(str(exc))}</code>")
                return

            if state.step == "password":
                assert state.client is not None
                try:
                    await state.client.sign_in(password=text)
                    try:
                        await message.delete()
                    except Exception:
                        pass
                    await _finalize_connect(message, user_id, state)
                except Exception as exc:
                    await message.answer(
                        f"❌ Parol noto'g'ri yoki xato: <code>{html.escape(str(exc))}</code>\nQaytadan kiriting yoki /cancel bosing."
                    )
                return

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
                    caption = build_admin_review_text(
                        job_id,
                        identification,
                        results,
                        search_url,
                        next_code=next_code,
                        fallback_url=await pipeline.get_fallback_url(job_id),
                    )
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
                    await _reply_publish_error(message, job_id, exc)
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
                    await _reply_publish_error(message, job_id, exc)
                return

        if text.isdigit():
            movie = await db.get_movie_by_code(text)
            if movie is not None:
                await _send_movie_or_episodes_to_user(message, db, movie, pipeline.channel_bot_username)
                return

        if user_id is not None and await is_admin(user_id):
            await message.answer(
                f"🔎 <b>{html.escape(text)}</b> bo'yicha Asilmediadan qidirilmoqda "
                "(topilmasa Google'dan ham qidiriladi)..."
            )
            job_id, identification, results = await pipeline.create_manual_search_job(
                admin_id=user_id,
                movie_name=text,
            )
            search_url = pipeline.asilmedia.build_search_url(text)
            next_code = await db.get_next_sequential_code(settings.next_movie_code)
            caption = build_admin_review_text(
                job_id,
                identification,
                results,
                search_url,
                next_code=next_code,
                fallback_url=await pipeline.get_fallback_url(job_id),
            )
            keyboard = build_admin_review_keyboard(job_id, results)
            await message.answer(caption, reply_markup=keyboard, disable_web_page_preview=True)
            return

        if user_id is not None:
            await _user_movie_search(message, user_id, text)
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