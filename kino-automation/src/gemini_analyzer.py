from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Literal

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

FALLBACK_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)

TRANSIENT_HTTP_CODES = (404, 429, 500, 502, 503, 504)


class MovieIdentification(BaseModel):
    """Structured movie identification output from Gemini."""

    is_movie_clip: bool = Field(
        description="True if the video is a clip from a movie, series, or animated film."
    )
    is_series: bool = Field(
        default=False,
        description="True if the clip is from a multi-episode TV series, anime, or multi-part serial.",
    )
    season: int | None = Field(
        default=None,
        description="Season number if identifiable from the clip, otherwise null.",
    )
    episode: int | None = Field(
        default=None,
        description="Episode number if identifiable from the clip, otherwise null.",
    )
    title_en: str = Field(
        default="",
        description="Original or English title of the movie/series. Empty if unknown.",
    )
    title_uz: str | None = Field(
        default=None,
        description="Common Uzbek title of the movie/series if known (e.g. 'Muqaddima').",
    )
    title_ru: str | None = Field(
        default=None,
        description="Russian title of the movie/series if known.",
    )
    year: int | None = Field(
        default=None,
        description="Release year of the movie/series if known.",
    )
    confidence: Literal["high", "medium", "low"] = Field(
        default="low",
        description="Confidence level of the movie identification.",
    )
    search_queries: list[str] = Field(
        default_factory=list,
        description="2-4 best search queries (Uzbek, English, Russian titles) to find this movie on Asilmedia.",
    )
    description_uz: str = Field(
        default="",
        description="Short 1-2 sentence spoiler-free movie synopsis in Uzbek for a Telegram channel post.",
    )
    reasoning_uz: str = Field(
        default="",
        description="Short explanation in Uzbek of visual/audio clues used to identify the movie.",
    )
    genre_uz: str = Field(
        default="",
        description="Genres in Uzbek, comma separated (e.g. 'Jangari, Drama'). Empty if unknown.",
    )
    country_uz: str = Field(
        default="",
        description="Country of production in Uzbek (e.g. 'AQSH'). Empty if unknown.",
    )
    director: str = Field(
        default="",
        description="Director's name. Empty if unknown.",
    )
    main_cast: list[str] = Field(
        default_factory=list,
        description="Up to 4 main actors. Empty list if unknown.",
    )


DEFAULT_IDENTIFY_PROMPT = """
Sen kino va seriallarni video lavha orqali aniqlaydigan mutaxassissan.
Senga Telegram guruhga tashlangan qisqa video lavha beriladi.
Videodagi kadrlar, aktyorlar, nutq/dialog, subtitrlar, musiqa va sahnaga qarab:
1. Bu kino, serial yoki multfilm lavhasi ekanligini aniqlang (`is_movie_clip`) hamda agar bu ko'p qismli serial bo'lsa `is_series=true` qiling (imkon bo'lsa `season` va `episode` raqamini ham aniqlang).
2. Kinoning asl/inglizcha nomini (`title_en`), o'zbek tilidagi mashhur tarjima nomini (`title_uz`) va ruscha nomini (`title_ru`) hamda chiqqan yilini (`year`) aniqlang.
3. Asilmedia.org saytidan qidirish uchun eng mos 2-4 ta qidiruv so'rovini (`search_queries`) tuzing (masalan, o'zbekcha nomi va inglizcha nomi alohida-alohida).
4. Kanalga post qo'yish uchun o'zbek tilida qisqa, spoylersiz 1-2 gapli tavsif (`description_uz`) yozing.
5. Adminga tushunarli bo'lishi uchun nega aynan shu kino deb topganingizni qisqacha (`reasoning_uz`) yozing.
6. Kino haqida qo'shimcha ma'lumot bering: janr (`genre_uz`, o'zbekcha), davlat (`country_uz`, o'zbekcha), rejissyor (`director`) va 4 tagacha asosiy aktyor (`main_cast`). Bu ma'lumotlarni aniq bilmasangiz, bo'sh qoldiring — o'ylab topmang.

Agar video umuman kino/serial bo'lmasa yoki aniqlab bo'lmasa, `is_movie_clip=false` yoki `confidence="low"` qilib qaytaring, taxminiy nom o'ylab topmang.
""".strip()


class GeminiVideoAnalyzer:
    """Identifies movies from short video clips using the Gemini Files + GenerateContent API."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.8-flash",
        prompt: str = DEFAULT_IDENTIFY_PROMPT,
        client: genai.Client | None = None,
    ) -> None:
        self._client = client or genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=45_000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        self.model = model
        self.prompt = prompt
        self._last_working_model: str | None = None
        # Google qidiruv (grounding) kvotasi tugasa, shu vaqtgacha qayta urinmaymiz
        self._grounding_blocked_until: float = 0.0

    def _candidate_models(self) -> list[str]:
        ordered = []
        if self._last_working_model:
            ordered.append(self._last_working_model)
        ordered.extend([self.model, *FALLBACK_MODELS])
        return list(dict.fromkeys(ordered))

    def _generate_with_failover(self, uploaded: object) -> object:
        last_error: Exception | None = None
        candidates = self._candidate_models()

        for attempt_round in range(2):
            for model_name in candidates:
                logger.info(
                    "Analyzing clip with model %s (round %d)...",
                    model_name,
                    attempt_round + 1,
                )
                try:
                    resp = self._client.models.generate_content(
                        model=model_name,
                        contents=[uploaded, self.prompt],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=MovieIdentification,
                            temperature=0.2,
                        ),
                    )
                    self._last_working_model = model_name
                    return resp
                except genai_errors.APIError as exc:
                    last_error = exc
                    code = getattr(exc, "code", None)
                    if code in TRANSIENT_HTTP_CODES:
                        if self._last_working_model == model_name:
                            self._last_working_model = None
                        logger.warning(
                            "Model %s unavailable (HTTP %s), trying next fallback...",
                            model_name,
                            code,
                        )
                        continue
                    raise
                except (TimeoutError, ConnectionError, OSError) as exc:
                    last_error = exc
                    logger.warning("Network/timeout error on %s (%s), trying next...", model_name, exc)
                    continue

            if attempt_round == 0:
                logger.warning("All Gemini models busy in round 1; waiting 3s before retry round 2...")
                time.sleep(3)

        raise RuntimeError(f"All Gemini models failed: {last_error}")

    def _analyze_sync(self, video_path: Path, poll_timeout_sec: int = 180) -> MovieIdentification:
        logger.info("Uploading %s to Gemini Files API...", video_path.name)
        uploaded = self._client.files.upload(file=str(video_path))
        try:
            deadline = time.monotonic() + poll_timeout_sec
            while True:
                state_name = getattr(getattr(uploaded, "state", None), "name", None) or str(
                    getattr(uploaded, "state", "")
                )
                if state_name == "ACTIVE":
                    break
                if state_name == "FAILED":
                    raise RuntimeError(f"Gemini file processing failed for {uploaded.name}")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Timed out waiting for Gemini file {uploaded.name}")
                time.sleep(1)
                uploaded = self._client.files.get(name=uploaded.name)

            response = self._generate_with_failover(uploaded)
            if getattr(response, "parsed", None) is not None and isinstance(
                response.parsed, MovieIdentification
            ):
                return response.parsed
            if not getattr(response, "text", None):
                raise RuntimeError("Gemini returned an empty response")
            return MovieIdentification.model_validate_json(response.text)
        finally:
            try:
                self._client.files.delete(name=uploaded.name)
            except Exception as exc:  # pragma: no cover - best-effort cleanup
                logger.warning("Failed to delete Gemini file %s: %s", uploaded.name, exc)

    async def identify_movie(self, video_path: Path) -> MovieIdentification:
        """Upload video clip, wait until processed, and return structured movie metadata."""
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        return await asyncio.to_thread(self._analyze_sync, video_path)

    # ------------------------------------------------------------------
    # Google Search (grounding): find Uzbek-language pages for a movie
    # ------------------------------------------------------------------
    def _grounded_search_sync(self, prompt: str) -> tuple[str, list[str]]:
        """Run Gemini with Google Search grounding. Returns (answer_text, grounding_urls)."""
        last_error: Exception | None = None
        quota_hit = False
        for model_name in self._candidate_models()[:3]:
            try:
                resp = self._client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        tools=[types.Tool(google_search=types.GoogleSearch())],
                        temperature=0.1,
                    ),
                )
                urls: list[str] = []
                for cand in getattr(resp, "candidates", None) or []:
                    meta = getattr(cand, "grounding_metadata", None)
                    for chunk in getattr(meta, "grounding_chunks", None) or []:
                        uri = getattr(getattr(chunk, "web", None), "uri", None)
                        if uri:
                            urls.append(uri)
                return (getattr(resp, "text", None) or ""), urls
            except genai_errors.APIError as exc:
                last_error = exc
                if getattr(exc, "code", None) == 429:
                    quota_hit = True
                logger.warning("Google-grounded search failed on %s (%s), trying next...", model_name, exc)
            except (TimeoutError, ConnectionError, OSError) as exc:
                last_error = exc
                logger.warning("Network error on %s during grounded search (%s)", model_name, exc)
        if quota_hit:
            self._grounding_blocked_until = time.monotonic() + 900
            raise RuntimeError("Google qidiruv kvotasi tugagan (429); 15 daqiqa kutiladi")
        raise RuntimeError(f"Google-grounded search failed: {last_error}")

    async def search_uzbek_pages(self, identification: MovieIdentification) -> tuple[str, list[str]]:
        """Ask Gemini (with Google Search) for pages where this movie exists in Uzbek."""
        if time.monotonic() < self._grounding_blocked_until:
            raise RuntimeError("Google qidiruv kvotasi tugagan, kutilmoqda")
        names = [n for n in (identification.title_uz, identification.title_en, identification.title_ru) if n]
        names_str = " / ".join(dict.fromkeys(names)) or "noma'lum"
        year_str = f" ({identification.year})" if identification.year else ""
        series_str = ""
        if identification.is_series:
            series_str = f" Bu serial: {identification.season or 1}-fasl, {identification.episode or 1}-qism."
        prompt = (
            f"Google'dan qidiring: «{names_str}»{year_str} kino/serialining O'ZBEK TILIDAGI "
            f"(o'zbekcha tarjima, o'zbek tilida, uzbek dub) versiyasi qaysi saytlarda bor?{series_str}\n"
            "Faqat shu kinoning o'zining sahifasiga olib boradigan to'g'ridan-to'g'ri havolalarni bering "
            "(bosh sahifa yoki qidiruv sahifasi emas), ko'pi bilan 5 ta. "
            "Har bir havolani alohida qatorda `URL: https://...` ko'rinishida yozing. "
            "Agar ishonchli havola topolmasangiz, faqat `YO'Q` deb yozing. Havolani o'ylab topmang."
        )
        return await asyncio.to_thread(self._grounded_search_sync, prompt)