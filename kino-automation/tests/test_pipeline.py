from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from google.genai import errors as genai_errors

from src.asilmedia_client import AsilmediaClient, AsilmediaMovieDetails, AsilmediaSearchResult, BotDeepLink
from src.config import Settings
from src.db import Database
from src.gemini_analyzer import GeminiVideoAnalyzer, MovieIdentification
from src.pipeline import (
    DownloadOptions,
    MoviePipeline,
    build_channel_caption,
    build_channel_keyboard,
    parse_download_options,
)
from src.userbot_client import (
    AsilmediaDailyLimitError,
    UserbotPool,
    UserbotService,
    _find_next_episode_button,
    _pick_best_button,
    _wait_next_bot_event,
    is_asilmedia_limit_message,
    parse_asilmedia_limit_wait_seconds,
    pick_navigation_button,
)
from src.main import _health_handler


def test_parse_search_html_ranks_year_and_title() -> None:
    html = """
    <html><body>
      <a href="https://asilmedia.org/999-boshqa-kino-2019.html">Boshqa kino 2019 Uzbek tilida</a>
      <a href="https://asilmedia.org/10761-muqaddima-uzbek-tilida-2010.html">Muqaddima / Inception 2010 Uzbek tilida</a>
      <a href="https://asilmedia.org/xfsearch/year/2010/">2010</a>
    </body></html>
    """
    results = AsilmediaClient.parse_search_html(
        html,
        base_url="https://asilmedia.org",
        query="Inception",
        preferred_year=2010,
    )
    assert len(results) == 2
    assert results[0].movie_id == "10761"
    assert results[0].year == 2010
    assert results[0].score > results[1].score


def test_parse_tme_link_variants() -> None:
    direct = AsilmediaClient.parse_tme_link("https://t.me/asilmediabot?start=s10761_abc123")
    assert direct is not None
    assert direct.bot_username == "asilmediabot"
    assert direct.start_payload == "s10761_abc123"

    snippet = '<script>window.parent.postMessage(JSON.stringify({path_full:"\\/asilmediabot?start=s55_xyz"}))</script>'
    parsed = AsilmediaClient.parse_tme_link(snippet)
    assert parsed is not None
    assert parsed.bot_username == "asilmediabot"
    assert parsed.start_payload == "s55_xyz"


def test_pick_best_button_prefers_quality_and_skips_subscribe() -> None:
    class Btn:
        def __init__(self, text: str, url: str | None = None) -> None:
            self.text = text
            self.url = url

    buttons = [
        [Btn("📢 Kanalga obuna bo'lish")],
        [Btn("480p"), Btn("720p HD"), Btn("1080p")],
        [Btn("❌ Bekor qilish")],
    ]
    picked = _pick_best_button(buttons, preferred_quality="720p")
    assert picked is not None
    assert picked[0] == 1
    assert picked[1] == 1
    assert "720" in picked[2]


@pytest.mark.asyncio
async def test_database_job_and_movie_lifecycle(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    await db.connect()
    try:
        job1 = await db.create_job(
            file_unique_id="uniq_1",
            clip_file_id="file_1",
            group_chat_id=-1001,
            group_message_id=42,
            sender_id=777,
        )
        assert job1 is not None
        dup = await db.create_job(
            file_unique_id="uniq_1",
            clip_file_id="file_1",
            group_chat_id=-1001,
            group_message_id=43,
            sender_id=777,
        )
        assert dup is None

        movie = await db.save_movie(
            title="Muqaddima / Inception (2010)",
            year=2010,
            storage_chat_id=-1003,
            storage_message_id=555,
            source_url="https://asilmedia.org/10761-muqaddima.html",
        )
        fetched = await db.get_movie_by_code(movie.code)
        assert fetched is not None
        assert fetched.storage_message_id == 555

        found = await db.search_movies("Inception")
        assert len(found) == 1

        await db.update_job(job1.id, status="published", movie_code=movie.code)
        stats = await db.get_stats()
        assert stats == {"movies": 1, "jobs_total": 1, "jobs_published": 1}
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_pipeline_hybrid_review_and_publish(tmp_path: Path) -> None:
    db = Database(tmp_path / "pipe.db")
    await db.connect()
    try:
        settings = Settings(
            bot_token="123:test",
            bot_username="my_kino_bot",
            public_bot_username=None,
            upload_to_public_bot=False,
            api_id=12345,
            api_hash="hash",
            discussion_group_id=-1001,
            target_channel_id=-1002,
            storage_channel_id=-1003,
            admin_ids=[999],
            gemini_api_key="gem_key",
            work_mode="hybrid",
            temp_dir=tmp_path / "tmp",
            db_path=tmp_path / "pipe.db",
        )
        settings.ensure_dirs()

        bot = MagicMock()
        async def fake_download(file: str, destination: Path) -> None:
            destination.write_bytes(b"fake mp4 bytes")

        bot.download = AsyncMock(side_effect=fake_download)
        bot.send_video = AsyncMock(return_value=MagicMock(message_id=88))
        bot.send_message = AsyncMock(return_value=MagicMock(message_id=89))

        userbot = MagicMock()
        userbot.fetch_movie_to_storage = AsyncMock(return_value=777)

        gemini = MagicMock()
        gemini.identify_movie = AsyncMock(
            return_value=MovieIdentification(
                is_movie_clip=True,
                title_en="Inception",
                title_uz="Muqaddima",
                year=2010,
                confidence="high",
                search_queries=["Muqaddima", "Inception"],
                description_uz="Tushlar ichiga kiruvchi o'g'ri haqida film.",
                reasoning_uz="Leonardo DiCaprio va aylanayotgan shahar sahnasi.",
            )
        )

        sample_result = AsilmediaSearchResult(
            movie_id="10761",
            title="Muqaddima / Inception 2010",
            url="https://asilmedia.org/10761-muqaddima.html",
            year=2010,
            score=10.0,
        )
        asilmedia = MagicMock()
        asilmedia.search_movies = AsyncMock(return_value=[sample_result])
        asilmedia.build_search_url = MagicMock(return_value="https://asilmedia.org/?story=Muqaddima")
        asilmedia.resolve_movie_details = AsyncMock(
            return_value=AsilmediaMovieDetails(
                result=sample_result,
                bot_link=BotDeepLink(
                    bot_username="asilmediabot",
                    start_payload="s10761_token",
                    full_url="https://t.me/asilmediabot?start=s10761_token",
                ),
                direct_urls=[],
            )
        )

        pipeline = MoviePipeline(
            settings=settings,
            db=db,
            bot=bot,
            userbot=userbot,
            gemini=gemini,
            asilmedia=asilmedia,
        )

        job = await db.create_job(
            file_unique_id="clip_u1",
            clip_file_id="clip_f1",
            group_chat_id=-1001,
            group_message_id=10,
            sender_id=500,
        )
        assert job is not None

        await pipeline.process_incoming_clip(job=job, file_size=1024)
        updated = await db.get_job(job.id)
        assert updated is not None
        assert updated.status == "awaiting_approval"
        bot.send_video.assert_awaited_once()
        assert bot.send_video.call_args.kwargs["chat_id"] == 999

        # Admin approves index 0
        movie = await pipeline.publish_from_job(job.id, result_index=0)
        assert movie is not None
        assert movie.storage_message_id == 777
        userbot.fetch_movie_to_storage.assert_awaited_once()

        # Posted to target channel with short clip and bot button
        assert bot.send_video.await_count == 2
        channel_call = bot.send_video.call_args_list[1]
        assert channel_call.kwargs["chat_id"] == -1002
        assert channel_call.kwargs["video"] == "clip_f1"
        assert movie.code in channel_call.kwargs["caption"]
    finally:
        await db.close()


def test_build_channel_caption() -> None:
    caption = build_channel_caption(
        title="Muqaddima (2010)",
        description_uz="Qisqa tavsif.",
        movie_code="123456",
        bot_username="kino_bot",
    )
    assert "Muqaddima (2010)" in caption
    assert "123456" in caption
    assert "@kino_bot" in caption


def test_pick_navigation_button_season_episode_and_pagination() -> None:
    class Btn:
        def __init__(self, text: str, url: str | None = None) -> None:
            self.text = text
            self.url = url

    season_menu = [[Btn("1-fasl"), Btn("2-fasl"), Btn("3-fasl")]]
    picked_s = pick_navigation_button(season_menu, target_season=2)
    assert picked_s is not None
    assert picked_s.category == "season"
    assert picked_s.text == "2-fasl"

    ep_menu = [
        [Btn("1-qism"), Btn("2-qism"), Btn("3-qism")],
        [Btn("Keyingi ➡")],
    ]
    picked_e = pick_navigation_button(ep_menu, target_episode=2)
    assert picked_e is not None
    assert picked_e.category == "episode"
    assert picked_e.text == "2-qism"

    picked_next = pick_navigation_button(ep_menu, target_episode=5)
    assert picked_next is not None
    assert picked_next.category == "pagination"
    assert "Keyingi" in picked_next.text


def test_parse_download_options_variants() -> None:
    o1 = parse_download_options("2-fasl 5-qism 1080p")
    assert o1 == DownloadOptions(season=2, episode_start=5, episode_end=5, quality="1080p")

    o2 = parse_download_options("1-fasl 1-5 qism 480p")
    assert o2 == DownloadOptions(season=1, episode_start=1, episode_end=5, quality="480p")

    o3 = parse_download_options("1080p", default_quality="720p")
    assert o3 == DownloadOptions(season=1, episode_start=1, episode_end=1, quality="1080p")


@pytest.mark.asyncio
async def test_pipeline_series_episode_range_stores_all_episodes(tmp_path: Path) -> None:
    db = Database(tmp_path / "series.db")
    await db.connect()
    try:
        settings = Settings(
            bot_token="123:test",
            bot_username="my_kino_bot",
            public_bot_username=None,
            upload_to_public_bot=False,
            api_id=12345,
            api_hash="hash",
            discussion_group_id=-1001,
            target_channel_id=-1002,
            storage_channel_id=-1003,
            admin_ids=[999],
            gemini_api_key="gem_key",
            work_mode="hybrid",
            temp_dir=tmp_path / "tmp",
            db_path=tmp_path / "series.db",
        )
        bot = MagicMock()
        bot.send_video = AsyncMock(return_value=MagicMock(message_id=90))

        userbot = MagicMock()
        userbot.fetch_episode_range_to_storage = AsyncMock(return_value=[(1, 301), (2, 302), (3, 303)])

        asilmedia = MagicMock()
        asilmedia.resolve_movie_details = AsyncMock(
            return_value=AsilmediaMovieDetails(
                result=AsilmediaSearchResult(
                    movie_id="500",
                    title="Chuqur / Cukur",
                    url="https://asilmedia.org/500-chuqur.html",
                    year=2017,
                ),
                bot_link=BotDeepLink(
                    bot_username="asilmediabot",
                    start_payload="s500_tok",
                    full_url="https://t.me/asilmediabot?start=s500_tok",
                ),
                direct_urls=[],
            )
        )

        pipeline = MoviePipeline(
            settings=settings,
            db=db,
            bot=bot,
            userbot=userbot,
            gemini=MagicMock(),
            asilmedia=asilmedia,
        )

        job = await db.create_job(
            file_unique_id="ser_u1",
            clip_file_id="ser_f1",
            group_chat_id=-1001,
            group_message_id=55,
            sender_id=111,
        )
        assert job is not None
        await db.update_job(
            job.id,
            status="awaiting_approval",
            gemini_data=MovieIdentification(
                is_movie_clip=True,
                is_series=True,
                season=1,
                episode=1,
                title_en="Cukur",
                title_uz="Chuqur",
                year=2017,
                confidence="high",
            ).model_dump(),
            asilmedia_data={
                "queries": ["Chuqur"],
                "results": [
                    {
                        "movie_id": "500",
                        "title": "Chuqur / Cukur",
                        "url": "https://asilmedia.org/500-chuqur.html",
                        "year": 2017,
                        "score": 10.0,
                    }
                ],
            },
        )

        movie = await pipeline.publish_from_job(
            job.id,
            result_index=0,
            options=DownloadOptions(season=1, episode_start=1, episode_end=3, quality="720p"),
        )
        assert movie is not None
        episodes = await db.get_movie_episodes(movie.id)
        assert [(e.season, e.episode, e.storage_message_id) for e in episodes] == [
            (1, 1, 301),
            (1, 2, 302),
            (1, 3, 303),
        ]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_manual_name_search_uploads_to_public_bot_and_posts_poster(tmp_path: Path) -> None:
    db = Database(tmp_path / "manual.db")
    await db.connect()
    try:
        settings = Settings(
            bot_token="123:test",
            bot_username="avtokinochibot",
            public_bot_username="UzKinoMov1eBot",
            upload_to_public_bot=True,
            next_movie_code=1032,
            api_id=12345,
            api_hash="hash",
            discussion_group_id=-1001,
            target_channel_id=-1002,
            storage_channel_id=-1003,
            admin_ids=[999],
            gemini_api_key="gem_key",
            work_mode="hybrid",
            temp_dir=tmp_path / "tmp",
            db_path=tmp_path / "manual.db",
        )
        bot = MagicMock()
        bot.send_photo = AsyncMock(return_value=MagicMock(message_id=120))

        userbot = MagicMock()
        userbot.fetch_movie_to_storage = AsyncMock(return_value=808)
        userbot.upload_storage_movie_to_public_bot = AsyncMock(return_value=1033)

        sample_result = AsilmediaSearchResult(
            movie_id="10761",
            title="Muqaddima / Inception 2010",
            url="https://asilmedia.org/10761-muqaddima.html",
            year=2010,
            score=10.0,
        )
        asilmedia = MagicMock()
        asilmedia.search_movies = AsyncMock(return_value=[sample_result])
        asilmedia.resolve_movie_details = AsyncMock(
            return_value=AsilmediaMovieDetails(
                result=sample_result,
                bot_link=BotDeepLink(
                    bot_username="asilmediabot",
                    start_payload="s10761_tok",
                    full_url="https://t.me/asilmediabot?start=s10761_tok",
                ),
                direct_urls=[],
                poster_url="https://asilmedia.org/poster.jpg",
            )
        )

        pipeline = MoviePipeline(
            settings=settings,
            db=db,
            bot=bot,
            userbot=userbot,
            gemini=MagicMock(),
            asilmedia=asilmedia,
        )

        job_id, ident, results = await pipeline.create_manual_search_job(
            admin_id=999,
            movie_name="Muqaddima",
        )
        assert len(results) == 1
        assert ident.title_uz == "Muqaddima"

        movie = await pipeline.publish_from_job(job_id, result_index=0)
        assert movie is not None
        assert movie.code == "1033"
        assert await db.get_next_sequential_code(1032) == 1034

        userbot.upload_storage_movie_to_public_bot.assert_awaited_once()
        bot.send_photo.assert_awaited_once()
        photo_call = bot.send_photo.call_args.kwargs
        assert photo_call["chat_id"] == -1002
        assert photo_call["photo"] == "https://asilmedia.org/poster.jpg"
        assert "@UzKinoMov1eBot" in photo_call["caption"]
        btn = photo_call["reply_markup"].inline_keyboard[0][0]
        assert btn.text == "🎬 Tomosha qilish"
        assert btn.url == "https://t.me/UzKinoMov1eBot?start=1033"
    finally:
        await db.close()


def test_build_channel_keyboard_uses_watch_button() -> None:
    kb = build_channel_keyboard("1027", "UzKinoMov1eBot")
    btn = kb.inline_keyboard[0][0]
    assert btn.text == "🎬 Tomosha qilish"
    assert btn.url == "https://t.me/UzKinoMov1eBot?start=1027"


def test_build_channel_caption_truncates_safely() -> None:
    long_desc = "Juda uzun kino tavsifi. " * 100
    caption = build_channel_caption(
        title="Muqaddima (2010)",
        description_uz=long_desc,
        movie_code="1032",
        bot_username="UzKinoMov1eBot",
    )
    assert len(caption) <= 1024
    assert caption.endswith("<code>1032</code>\n📥 Tomosha qilish: @UzKinoMov1eBot")


@pytest.mark.asyncio
async def test_gemini_analyzer_falls_back_on_503_to_flash_lite(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"mp4")

    uploaded_obj = MagicMock(name="files/123", state=MagicMock(name="ACTIVE"))
    uploaded_obj.name = "files/123"
    uploaded_obj.state.name = "ACTIVE"

    called_models: list[str] = []

    def fake_generate_content(*, model: str, contents: object, config: object) -> object:
        called_models.append(model)
        if model != "gemini-3.5-flash-lite":
            raise genai_errors.ServerError(
                503,
                {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}},
                None,
            )
        parsed = MovieIdentification(
            is_movie_clip=True,
            title_en="Inception",
            title_uz="Muqaddima",
            year=2010,
            confidence="high",
        )
        return MagicMock(parsed=parsed, text=parsed.model_dump_json())

    fake_client = MagicMock()
    fake_client.files.upload.return_value = uploaded_obj
    fake_client.files.delete.return_value = None
    fake_client.models.generate_content.side_effect = fake_generate_content

    analyzer = GeminiVideoAnalyzer(api_key="test", model="gemini-3.8-flash", client=fake_client)
    res = await analyzer.identify_movie(clip)
    assert res.title_en == "Inception"
    assert "gemini-3.8-flash" in called_models
    assert "gemini-3.5-flash-lite" in called_models
    fake_client.files.delete.assert_called_once_with(name="files/123")


@pytest.mark.asyncio
async def test_assign_manual_name_preserves_clip_after_failure(tmp_path: Path) -> None:
    db = Database(tmp_path / "recover.db")
    await db.connect()
    try:
        settings = Settings(
            bot_token="123:test",
            bot_username="avtokinochibot",
            public_bot_username="UzKinoMov1eBot",
            upload_to_public_bot=False,
            api_id=12345,
            api_hash="hash",
            discussion_group_id=-1001,
            target_channel_id=-1002,
            storage_channel_id=-1003,
            admin_ids=[999],
            gemini_api_key="gem_key",
            temp_dir=tmp_path / "tmp",
            db_path=tmp_path / "recover.db",
        )
        sample_result = AsilmediaSearchResult(
            movie_id="10761",
            title="Muqaddima / Inception 2010",
            url="https://asilmedia.org/10761-muqaddima.html",
            year=2010,
            score=10.0,
        )
        asilmedia = MagicMock()
        asilmedia.search_movies = AsyncMock(return_value=[sample_result])

        pipeline = MoviePipeline(
            settings=settings,
            db=db,
            bot=MagicMock(),
            userbot=MagicMock(),
            gemini=MagicMock(),
            asilmedia=asilmedia,
        )
        job = await db.create_job(
            file_unique_id="fail_clip",
            clip_file_id="orig_clip_id",
            group_chat_id=-1001,
            group_message_id=77,
            sender_id=500,
        )
        assert job is not None
        await db.update_job(job.id, status="failed", error_message="503")

        ident, results = await pipeline.assign_manual_name_to_job(job.id, "Muqaddima")
        assert ident.title_uz == "Muqaddima"
        assert len(results) == 1
        updated = await db.get_job(job.id)
        assert updated is not None
        assert updated.status == "awaiting_approval"
        assert updated.clip_file_id == "orig_clip_id"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_custom_code_bot_only_does_not_post_to_channel(tmp_path: Path) -> None:
    db = Database(tmp_path / "customcode.db")
    await db.connect()
    try:
        settings = Settings(
            bot_token="123:test",
            bot_username="avtokinochibot",
            public_bot_username="UzKinoMov1eBot",
            upload_to_public_bot=True,
            next_movie_code=1032,
            api_id=12345,
            api_hash="hash",
            discussion_group_id=-1001,
            target_channel_id=-1002,
            storage_channel_id=-1003,
            admin_ids=[999],
            gemini_api_key="gem_key",
            temp_dir=tmp_path / "tmp",
            db_path=tmp_path / "customcode.db",
        )
        bot = MagicMock()
        bot.send_video = AsyncMock()
        bot.send_photo = AsyncMock()
        bot.send_message = AsyncMock()

        userbot = MagicMock()
        userbot.fetch_movie_to_storage = AsyncMock(return_value=909)
        userbot.upload_storage_movie_to_public_bot = AsyncMock(return_value=1050)

        sample_result = AsilmediaSearchResult(
            movie_id="18511",
            title="Umid: Adashgan kelgindilar 2026",
            url="https://asilmedia.org/18511-umid.html",
            year=2026,
            score=9.0,
        )
        asilmedia = MagicMock()
        asilmedia.search_movies = AsyncMock(return_value=[sample_result])
        asilmedia.resolve_movie_details = AsyncMock(
            return_value=AsilmediaMovieDetails(
                result=sample_result,
                bot_link=BotDeepLink(
                    bot_username="asilmediabot",
                    start_payload="s18511_tok",
                    full_url="https://t.me/asilmediabot?start=s18511_tok",
                ),
                direct_urls=[],
            )
        )

        pipeline = MoviePipeline(
            settings=settings,
            db=db,
            bot=bot,
            userbot=userbot,
            gemini=MagicMock(),
            asilmedia=asilmedia,
        )
        job_id, _, _ = await pipeline.create_manual_search_job(
            admin_id=999,
            movie_name="Umid: Adashgan kelgindilar",
        )
        movie = await pipeline.publish_from_job(
            job_id,
            result_index=0,
            custom_code=1050,
            post_to_channel=False,
        )
        assert movie is not None
        assert movie.code == "1050"
        userbot.upload_storage_movie_to_public_bot.assert_awaited_once()
        assert userbot.upload_storage_movie_to_public_bot.call_args.kwargs["start_code"] == 1050
        bot.send_video.assert_not_awaited()
        bot.send_photo.assert_not_awaited()
        bot.send_message.assert_not_awaited()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_wait_next_bot_event_handles_telethon_futures() -> None:
    loop = asyncio.get_running_loop()
    resp_fut = loop.create_future()
    edit_fut = loop.create_future()
    expected_msg = MagicMock(raw_text="720p")
    resp_fut.set_result(expected_msg)

    conv = MagicMock()
    conv.get_response.return_value = resp_fut
    conv.get_edit.return_value = edit_fut

    result = await _wait_next_bot_event(conv, timeout=5.0)
    assert result is expected_msg
    assert edit_fut.cancelled()


@pytest.mark.asyncio
async def test_database_admins_and_daily_quota(tmp_path: Path) -> None:
    db = Database(tmp_path / "admins.db")
    await db.connect()
    try:
        assert await db.get_all_admin_ids([100]) == [100]
        assert await db.add_admin(200, added_by=100) is True
        assert await db.add_admin(200, added_by=100) is False
        assert await db.get_all_admin_ids([100]) == [100, 200]
        assert await db.remove_admin(200) is True
        assert await db.get_all_admin_ids([100]) == [100]

        assert await db.get_daily_asilmedia_count() == 0
        assert await db.increment_daily_asilmedia_count(5) == 5
        assert await db.increment_daily_asilmedia_count(3) == 8
    finally:
        await db.close()


def test_pick_navigation_button_strict_match_returns_none_when_missing() -> None:
    class Btn:
        def __init__(self, text: str, url: str | None = None) -> None:
            self.text = text
            self.url = url

    seasons = [[Btn("1-fasl"), Btn("2-fasl")]]
    assert pick_navigation_button(seasons, target_season=3, strict_match=True) is None
    assert pick_navigation_button(seasons, target_season=2, strict_match=True) is not None


@pytest.mark.asyncio
async def test_publish_all_series_from_job_saves_all_seasons_and_episodes(tmp_path: Path) -> None:
    db = Database(tmp_path / "all_series.db")
    await db.connect()
    try:
        settings = Settings(
            bot_token="123:test",
            bot_username="avtokinochibot",
            public_bot_username="UzKinoMov1eBot",
            upload_to_public_bot=True,
            next_movie_code=1032,
            api_id=12345,
            api_hash="hash",
            discussion_group_id=-1001,
            target_channel_id=-1002,
            storage_channel_id=-1003,
            admin_ids=[999],
            gemini_api_key="gem_key",
            temp_dir=tmp_path / "tmp",
            db_path=tmp_path / "all_series.db",
        )
        bot = MagicMock()
        bot.send_photo = AsyncMock(return_value=MagicMock(message_id=200))

        userbot = MagicMock()
        userbot.fetch_all_series_to_storage = AsyncMock(
            return_value=([(1, 1, 501), (1, 2, 502), (2, 1, 503)], None)
        )
        userbot.upload_storage_movie_to_public_bot = AsyncMock(side_effect=[1032, 1033, 1034])

        sample_result = AsilmediaSearchResult(
            movie_id="11637",
            title="Mentalist / The Mentalist 2008",
            url="https://asilmedia.org/11637-mentalist.html",
            year=2008,
            score=9.0,
        )
        asilmedia = MagicMock()
        asilmedia.search_movies = AsyncMock(return_value=[sample_result])
        asilmedia.resolve_movie_details = AsyncMock(
            return_value=AsilmediaMovieDetails(
                result=sample_result,
                bot_link=BotDeepLink(
                    bot_username="asilmediabot",
                    start_payload="s11637_tok",
                    full_url="https://t.me/asilmediabot?start=s11637_tok",
                ),
                direct_urls=[],
                poster_url="https://asilmedia.org/mentalist.jpg",
            )
        )

        pipeline = MoviePipeline(
            settings=settings,
            db=db,
            bot=bot,
            userbot=userbot,
            gemini=MagicMock(),
            asilmedia=asilmedia,
        )
        job_id, _, _ = await pipeline.create_manual_search_job(admin_id=999, movie_name="Mentalist")
        movie, count, stop_reason = await pipeline.publish_all_series_from_job(job_id, result_index=0)

        assert count == 3
        assert stop_reason is None
        assert movie.code == "1032"
        assert await db.get_daily_asilmedia_count() == 3
        eps = await db.get_movie_episodes(movie.id)
        assert [(e.season, e.episode, e.storage_message_id) for e in eps] == [
            (1, 1, 501),
            (1, 2, 502),
            (2, 1, 503),
        ]
        bot.send_photo.assert_awaited_once()
        markup = bot.send_photo.call_args.kwargs["reply_markup"]
        assert "Barcha qismlar (3 ta)" in markup.inline_keyboard[0][0].text
    finally:
        await db.close()


def test_userbot_accepts_string_session() -> None:
    from telethon.crypto import AuthKey
    from telethon.sessions import StringSession

    ss = StringSession()
    ss.set_dc(2, "149.154.167.40", 443)
    ss.auth_key = AuthKey(b"\x01" * 256)
    saved = ss.save()
    assert saved
    svc = UserbotService("unused", 12345, "hash", string_session=saved)
    assert isinstance(svc.client.session, StringSession)


@pytest.mark.asyncio
async def test_health_handler_returns_ok() -> None:
    resp = await _health_handler(MagicMock())
    assert resp.status == 200
    assert resp.text == "OK"


def test_asilmedia_limit_detection_and_wait_parser() -> None:
    sample = (
        "📥 Kunlik chegaraga yetdingiz\n\n"
        "Bugun 12 xil kino/serial oldingiz — kuniga shuncha beriladi.\n"
        "⏳ Yangi kino 1 soat 6 daqiqadan keyin ochiladi."
    )
    assert is_asilmedia_limit_message(sample) is True
    assert parse_asilmedia_limit_wait_seconds(sample) == 3960
    assert is_asilmedia_limit_message("Mana sizning kinongiz") is False


def test_pick_navigation_button_matches_real_asilmedia_series_screenshots() -> None:
    class Btn:
        def __init__(self, text: str, url: str | None = None) -> None:
            self.text = text
            self.url = url

    # Screenshot 1 & 5: Quality screen
    q_menu = [
        [Btn("🔥 1080P · 236 MB")],
        [Btn("✨ 720P · 236 MB")],
        [Btn("📺 480P · 236 MB")],
        [Btn("⬅️ Qismlar")],
        [Btn("🌐 Saytda tomosha qilish", url="https://asilmedia.org")],
    ]
    picked_q = pick_navigation_button(q_menu, preferred_quality="720p")
    assert picked_q is not None
    assert picked_q.category == "quality"
    assert "720P" in picked_q.text

    # Screenshot 2: Episode screen with plain numbers + skip buttons
    ep_menu = [
        [Btn("1"), Btn("2"), Btn("3"), Btn("4"), Btn("5")],
        [Btn("6"), Btn("7"), Btn("8"), Btn("9"), Btn("10")],
        [Btn("⬅️ Fasllar")],
        [Btn("🔔 Yangi qism chiqsa xabar ber")],
    ]
    picked_ep = pick_navigation_button(ep_menu, target_episode=7, message_text="1-fasl — qismni tanlang:")
    assert picked_ep is not None
    assert picked_ep.category == "episode"
    assert picked_ep.text == "7"

    # Screenshot 3: Video message with '⏩ Keyingi qism'
    vid_btns = [
        [Btn("⏩ Keyingi qism")],
        [Btn("🌐 Saytda tomosha qilish", url="https://asilmedia.org")],
    ]
    nxt = _find_next_episode_button(vid_btns)
    assert nxt is not None
    assert nxt[2] == "⏩ Keyingi qism"


@pytest.mark.asyncio
async def test_userbot_pool_rotates_when_primary_hits_daily_limit(tmp_path: Path) -> None:
    db = Database(tmp_path / "pool.db")
    await db.connect()
    try:
        acc = await db.add_userbot_account(
            owner_admin_id=8427195901,
            phone="+998901234567",
            label="@admin2",
            string_session="dummy_session",
        )
        assert acc.label == "@admin2"

        primary = MagicMock(spec=UserbotService)
        primary.label = "@primary"
        primary.fetch_movie_to_storage = AsyncMock(
            side_effect=AsilmediaDailyLimitError(
                "Kunlik chegaraga yetdingiz. Yangi kino 1 soat 6 daqiqadan keyin ochiladi.",
                retry_after_seconds=3960,
            )
        )

        backup = MagicMock(spec=UserbotService)
        backup.label = "@admin2"
        backup.fetch_movie_to_storage = AsyncMock(return_value=999)

        pool = UserbotPool(primary=primary, db=db, api_id=123, api_hash="hash")
        pool._extra_services[acc.id] = backup

        msg_id = await pool.fetch_movie_to_storage(
            bot_username="asilmediabot",
            storage_chat_id=-1006097022121,
            start_payload="s15722_abc",
        )
        assert msg_id == 999
        primary.fetch_movie_to_storage.assert_awaited_once()
        backup.fetch_movie_to_storage.assert_awaited_once()
        assert pool._primary_cooldown_until is not None

        accounts = await db.list_userbot_accounts()
        assert accounts[0].daily_count == 1
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_pipeline_updates_group_status_message(tmp_path: Path) -> None:
    db = Database(tmp_path / "status.db")
    await db.connect()
    try:
        settings = Settings(
            bot_token="123:test",
            bot_username="avtokinochibot",
            public_bot_username=None,
            upload_to_public_bot=False,
            api_id=12345,
            api_hash="hash",
            discussion_group_id=-1001,
            target_channel_id=-1002,
            storage_channel_id=-1003,
            admin_ids=[999],
            gemini_api_key="gem_key",
            work_mode="hybrid",
            temp_dir=tmp_path / "tmp",
            db_path=tmp_path / "status.db",
        )
        settings.ensure_dirs()

        bot = MagicMock()

        async def fake_dl(file: str, destination: Path) -> None:
            destination.write_bytes(b"mp4")

        bot.download = AsyncMock(side_effect=fake_dl)
        bot.send_video = AsyncMock(return_value=MagicMock(message_id=50))
        bot.edit_message_text = AsyncMock()

        gemini = MagicMock()
        gemini.identify_movie = AsyncMock(
            return_value=MovieIdentification(
                is_movie_clip=True,
                title_en="Monarch",
                title_uz="Monarx",
                year=2023,
                confidence="high",
            )
        )
        asilmedia = MagicMock()
        asilmedia.search_movies = AsyncMock(return_value=[])
        asilmedia.build_search_url = MagicMock(return_value="https://asilmedia.org")

        pipeline = MoviePipeline(
            settings=settings,
            db=db,
            bot=bot,
            userbot=MagicMock(),
            gemini=gemini,
            asilmedia=asilmedia,
        )
        job = await db.create_job(
            file_unique_id="grp_u1",
            clip_file_id="grp_f1",
            group_chat_id=-1001,
            group_message_id=20,
            sender_id=555,
        )
        assert job is not None
        await pipeline.process_incoming_clip(job=job, file_size=100, status_message_id=21)
        bot.edit_message_text.assert_awaited_once()
        edit_kwargs = bot.edit_message_text.call_args.kwargs
        assert edit_kwargs["message_id"] == 21
        assert "Monarx" in edit_kwargs["text"]
    finally:
        await db.close()
