from __future__ import annotations

import asyncio
import json
import logging
import re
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

# Kvota tugagan kalitga qayta urinishdan oldingi pauza (soniya)
QUOTA_COOLDOWN_SEC = 600
GROUNDING_COOLDOWN_SEC = 900


class GeminiQuotaError(RuntimeError):
    """Joriy Gemini API kalitining kvotasi (429) tugagan."""


def _build_client(api_key: str) -> genai.Client:
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=45_000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def _load_backup_keys_from_settings() -> list[str]:
    """.env dagi GEMINI_BACKUP_KEYS ni o'qiydi (main.py o'zgartirilmagan bo'lsa ham ishlashi uchun)."""
    try:
        from src.config import Settings

        return Settings().gemini_backup_key_list
    except Exception as exc:  # pragma: no cover - sozlamalar o'qilmasa zaxira kalitlarsiz davom etamiz
        logger.warning("Could not load GEMINI_BACKUP_KEYS: %s", exc)
        return []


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
    is_upcoming: bool = Field(
        default=False,
        description="True only if the movie is announced but NOT yet released (future premiere) as far as you know.",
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
7. Agar kino e'lon qilingan, lekin hali premyerasi bo'lmagan bo'lsa (bilishingizcha), `is_upcoming=true` qiling; aks holda `false`.

Agar video umuman kino/serial bo'lmasa yoki aniqlab bo'lmasa, `is_movie_clip=false` yoki `confidence="low"` qilib qaytaring, taxminiy nom o'ylab topmang.
""".strip()


class GeminiVideoAnalyzer:
    """Identifies movies from short video clips using the Gemini Files + GenerateContent API.

    Bir nechta API kalit bilan ishlaydi: asosiy kalit kvotasi (429) tugasa, zaxira kalitga o'tadi.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.8-flash",
        prompt: str = DEFAULT_IDENTIFY_PROMPT,
        client: genai.Client | None = None,
        backup_keys: list[str] | None = None,
    ) -> None:
        if backup_keys is None:
            backup_keys = _load_backup_keys_from_settings()
        unique_backup = [k.strip() for k in dict.fromkeys(backup_keys) if k and k.strip() and k.strip() != api_key]

        self._clients: list[genai.Client] = [client or _build_client(api_key)]
        self._clients.extend(_build_client(k) for k in unique_backup)
        self._client = self._clients[0]  # eski kod bilan moslik uchun
        self.model = model
        self.prompt = prompt
        self._last_working_model: str | None = None
        # Har bir kalit uchun: kvota tugagan bo'lsa, qaysi vaqtgacha kutish
        self._block_until: list[float] = [0.0] * len(self._clients)
        self._grounding_block_until: list[float] = [0.0] * len(self._clients)
        logger.info("Gemini API kalitlari soni: %d (1 asosiy + %d zaxira)", len(self._clients), len(self._clients) - 1)

    def _candidate_models(self) -> list[str]:
        ordered = []
        if self._last_working_model:
            ordered.append(self._last_working_model)
        ordered.extend([self.model, *FALLBACK_MODELS])
        return list(dict.fromkeys(ordered))

    def _key_order(self) -> list[int]:
        """Avval kvotasi tugamagan kalitlar, keyin (oxirgi chora sifatida) pauzadagilari."""
        now = time.monotonic()
        indexes = range(len(self._clients))
        ready = [i for i in indexes if now >= self._block_until[i]]
        waiting = sorted((i for i in indexes if now < self._block_until[i]), key=lambda i: self._block_until[i])
        return ready + waiting

    def _generate_with_failover(self, client: genai.Client, uploaded: object) -> object:
        last_error: Exception | None = None
        candidates = self._candidate_models()

        for attempt_round in range(2):
            quota_hits = 0
            for model_name in candidates:
                logger.info(
                    "Analyzing clip with model %s (round %d)...",
                    model_name,
                    attempt_round + 1,
                )
                try:
                    resp = client.models.generate_content(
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
                    if code == 429:
                        quota_hits += 1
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

            if quota_hits:
                # Kvota tugagan: kutishdan ko'ra zaxira kalitga o'tgan ma'qul.
                raise GeminiQuotaError(f"Gemini kvotasi tugagan: {last_error}")

            if attempt_round == 0:
                logger.warning("All Gemini models busy in round 1; waiting 3s before retry round 2...")
                time.sleep(3)

        raise RuntimeError(f"All Gemini models failed: {last_error}")

    def _analyze_with_client(
        self,
        client: genai.Client,
        video_path: Path,
        poll_timeout_sec: int,
    ) -> MovieIdentification:
        logger.info("Uploading %s to Gemini Files API...", video_path.name)
        try:
            uploaded = client.files.upload(file=str(video_path))
        except genai_errors.APIError as exc:
            if getattr(exc, "code", None) == 429:
                raise GeminiQuotaError(f"Gemini Files kvotasi tugagan: {exc}") from exc
            raise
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
                uploaded = client.files.get(name=uploaded.name)

            response = self._generate_with_failover(client, uploaded)
            if getattr(response, "parsed", None) is not None and isinstance(
                response.parsed, MovieIdentification
            ):
                return response.parsed
            if not getattr(response, "text", None):
                raise RuntimeError("Gemini returned an empty response")
            return MovieIdentification.model_validate_json(response.text)
        finally:
            try:
                client.files.delete(name=uploaded.name)
            except Exception as exc:  # pragma: no cover - best-effort cleanup
                logger.warning("Failed to delete Gemini file %s: %s", uploaded.name, exc)

    def _analyze_sync(self, video_path: Path, poll_timeout_sec: int = 180) -> MovieIdentification:
        last_error: Exception | None = None
        for idx in self._key_order():
            try:
                return self._analyze_with_client(self._clients[idx], video_path, poll_timeout_sec)
            except GeminiQuotaError as exc:
                last_error = exc
                self._block_until[idx] = time.monotonic() + QUOTA_COOLDOWN_SEC
                logger.warning("Gemini kalit #%d kvotasi tugadi, keyingi kalitga o'tilmoqda...", idx + 1)
        raise last_error or RuntimeError("Gemini kalitlari mavjud emas")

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
        now = time.monotonic()
        key_indexes = [i for i in range(len(self._clients)) if now >= self._grounding_block_until[i]]
        if not key_indexes:
            raise GeminiQuotaError("Barcha Gemini kalitlarida Google qidiruv kvotasi tugagan; kutilmoqda")

        last_error: Exception | None = None
        for idx in key_indexes:
            client = self._clients[idx]
            quota_hit = False
            for model_name in self._candidate_models()[:3]:
                try:
                    resp = client.models.generate_content(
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
                    logger.warning(
                        "Google-grounded search failed on %s (key #%d): %s", model_name, idx + 1, str(exc)[:160]
                    )
                except (TimeoutError, ConnectionError, OSError) as exc:
                    last_error = exc
                    logger.warning("Network error on %s during grounded search (%s)", model_name, exc)
            if quota_hit:
                self._grounding_block_until[idx] = time.monotonic() + GROUNDING_COOLDOWN_SEC
                logger.warning("Gemini kalit #%d: Google qidiruv kvotasi tugadi, keyingisiga o'tilmoqda...", idx + 1)

        raise RuntimeError(f"Google-grounded search failed: {last_error}")

    async def search_uzbek_pages(self, identification: MovieIdentification) -> tuple[str, list[str]]:
        """Ask Gemini (with Google Search) for pages where this movie exists in Uzbek."""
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

    # ------------------------------------------------------------------
    # Matnli JSON so'rov (public botni boshqarish agenti uchun)
    # ------------------------------------------------------------------
    def _plan_json_sync(self, prompt: str) -> dict:
        last_error: Exception | None = None
        for idx in self._key_order():
            client = self._clients[idx]
            for model_name in self._candidate_models()[:3]:
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            temperature=0.1,
                        ),
                    )
                    text = (getattr(resp, "text", None) or "").strip()
                    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
                    data = json.loads(text)
                    if isinstance(data, list) and data and isinstance(data[0], dict):
                        data = data[0]
                    if not isinstance(data, dict):
                        raise ValueError("Gemini JSON obyekt qaytarmadi")
                    return data
                except genai_errors.APIError as exc:
                    last_error = exc
                    if getattr(exc, "code", None) == 429:
                        self._block_until[idx] = time.monotonic() + QUOTA_COOLDOWN_SEC
                        logger.warning("Gemini kalit #%d kvotasi tugadi (agent), keyingisiga o'tilmoqda...", idx + 1)
                        break
                    logger.warning("Gemini %s xatosi (agent): %s", model_name, str(exc)[:160])
                except (ValueError, TimeoutError, ConnectionError, OSError) as exc:
                    last_error = exc
                    logger.warning("Gemini %s javobi yaroqsiz (agent): %s", model_name, str(exc)[:160])
        raise RuntimeError(f"Gemini rejalashtira olmadi: {last_error}")

    async def plan_json(self, prompt: str) -> dict:
        """Matnli so'rovga Gemini'dan JSON obyekt oladi (kalitlar va modellar almashtirib sinaladi)."""
        return await asyncio.to_thread(self._plan_json_sync, prompt)