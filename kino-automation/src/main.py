from __future__ import annotations

import asyncio
import logging
import os

from aiohttp import web
from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode

from src.asilmedia_client import AsilmediaClient
from src.bot_handlers import create_router, sync_bot_commands
from src.config import Settings
from src.db import Database
from src.gemini_analyzer import GeminiVideoAnalyzer
from src.pipeline import MoviePipeline
from src.userbot_client import UserbotPool, UserbotService


async def _health_handler(_request: web.Request) -> web.Response:
    return web.Response(text="OK")


async def _start_health_server(port: int) -> web.AppRunner:
    app = web.Application()
    app.router.add_get("/", _health_handler)
    app.router.add_get("/health", _health_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host="0.0.0.0", port=port)
    await site.start()
    logging.getLogger(__name__).info("Health check server listening on 0.0.0.0:%s", port)
    return runner


async def run_app() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    settings = Settings()
    settings.ensure_dirs()

    db = Database(settings.db_path)
    await db.connect()

    bot = Bot(
        token=settings.bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    primary_userbot = UserbotService(
        session_name=settings.telethon_session,
        api_id=settings.api_id,
        api_hash=settings.api_hash,
        string_session=settings.telethon_string_session,
    )
    userbot_pool = UserbotPool(
        primary=primary_userbot,
        db=db,
        api_id=settings.api_id,
        api_hash=settings.api_hash,
    )
    gemini = GeminiVideoAnalyzer(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
    )
    asilmedia = AsilmediaClient(base_url=settings.asilmedia_base_url)

    pipeline = MoviePipeline(
        settings=settings,
        db=db,
        bot=bot,
        userbot=userbot_pool,
        gemini=gemini,
        asilmedia=asilmedia,
    )

    dp = Dispatcher()
    dp.include_router(create_router(settings=settings, db=db, pipeline=pipeline))

    health_runner: web.AppRunner | None = None
    port_env = os.environ.get("PORT", "").strip()
    if port_env.isdigit():
        health_runner = await _start_health_server(int(port_env))

    await userbot_pool.start()
    await sync_bot_commands(bot, settings, db)
    try:
        logging.getLogger(__name__).info("Bot polling started (mode=%s)...", pipeline.work_mode)
        await dp.start_polling(bot)
    finally:
        if health_runner is not None:
            await health_runner.cleanup()
        await userbot_pool.stop()
        await bot.session.close()
        await db.close()


if __name__ == "__main__":
    asyncio.run(run_app())
