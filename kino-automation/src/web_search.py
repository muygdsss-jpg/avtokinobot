from __future__ import annotations

import asyncio
import logging
import re
from urllib.parse import parse_qs, quote, urlparse

import aiohttp
from bs4 import BeautifulSoup

from src.gemini_analyzer import GeminiVideoAnalyzer, MovieIdentification

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+")
# O'zbek tilida ekanligini bildiruvchi belgilar (turli apostrof variantlari bilan)
_UZBEK_MARKER_RE = re.compile(r"o['`ʻ‘’ʼ]?zbek|uzbek|ozbek|tarjima", re.IGNORECASE)
_SKIP_HOSTS = ("google.", "gstatic.", "vertexaisearch.", "googleusercontent.", "duckduckgo.")
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}
_MAX_CANDIDATES = 8
_MAX_PAGE_BYTES = 400_000


def _title_keys(identification: MovieIdentification) -> list[str]:
    keys = [identification.title_uz, identification.title_en, identification.title_ru]
    return [k.strip().lower() for k in dict.fromkeys(keys) if k and len(k.strip()) >= 3]


def _extract_urls(text: str, grounding_urls: list[str]) -> list[str]:
    urls = [u.rstrip(".,;") for u in _URL_RE.findall(text or "")]
    urls.extend(grounding_urls)
    return list(dict.fromkeys(urls))[:_MAX_CANDIDATES]


async def _duckduckgo_candidates(identification: MovieIdentification) -> list[str]:
    """API kalitsiz zaxira qidiruv: DuckDuckGo natijalaridagi havolalar."""
    names = [n for n in dict.fromkeys([identification.title_uz, identification.title_en]) if n and n.strip()]
    if not names:
        return []
    year = f" {identification.year}" if identification.year else ""
    queries = [f"{name.strip()}{year} o'zbek tilida kino" for name in names[:2]]

    found: list[str] = []
    timeout = aiohttp.ClientTimeout(total=15)
    async with aiohttp.ClientSession(headers=_HEADERS, timeout=timeout) as session:
        for query in queries:
            try:
                async with session.get(f"https://html.duckduckgo.com/html/?q={quote(query)}") as resp:
                    if resp.status != 200:
                        logger.warning("DuckDuckGo status %s for %r", resp.status, query)
                        continue
                    html_text = await resp.text(errors="ignore")
            except Exception as exc:
                logger.warning("DuckDuckGo search failed for %r: %s", query, exc)
                continue
            soup = BeautifulSoup(html_text, "html.parser")
            for anchor in soup.select("a.result__a"):
                href = anchor.get("href", "")
                if "uddg=" in href:
                    target = parse_qs(urlparse(href).query).get("uddg", [""])[0]
                else:
                    target = href
                if target.startswith("//"):
                    target = "https:" + target
                if target.startswith("http"):
                    found.append(target)
    return list(dict.fromkeys(found))[:_MAX_CANDIDATES]


async def _verify_page(
    session: aiohttp.ClientSession,
    url: str,
    keys: list[str],
    year: int | None,
) -> str | None:
    """Open the page; accept only if it exists, mentions the movie title and Uzbek language."""
    try:
        async with session.get(url, allow_redirects=True) as resp:
            if resp.status != 200:
                logger.info("Havola rad etildi (status %s): %s", resp.status, url)
                return None
            final_url = str(resp.url)
            host = (urlparse(final_url).hostname or "").lower()
            if not host or any(skip in host for skip in _SKIP_HOSTS):
                return None
            raw = await resp.content.read(_MAX_PAGE_BYTES)
            page = raw.decode(resp.get_encoding() or "utf-8", errors="ignore").lower()
    except Exception as exc:
        logger.debug("Verify failed for %s: %s", url, exc)
        return None

    title_ok = False
    for key in keys:
        if key not in page:
            continue
        # Juda qisqa nomlar (masalan "It") uchun yil ham sahifada bo'lishi shart.
        if len(key) < 5 and year is not None and str(year) not in page:
            continue
        title_ok = True
        break
    if not title_ok:
        logger.info("Havola rad etildi (kino nomi sahifada yo'q): %s", final_url)
        return None
    if not _UZBEK_MARKER_RE.search(page):
        logger.info("Havola rad etildi (o'zbek tili belgisi yo'q): %s", final_url)
        return None
    return final_url


async def find_uzbek_movie_link(
    gemini: GeminiVideoAnalyzer,
    identification: MovieIdentification,
) -> str | None:
    """Search Google (via Gemini grounding) for an Uzbek-language page of the movie and verify it."""
    candidates: list[str] = []
    try:
        text, grounding_urls = await gemini.search_uzbek_pages(identification)
        candidates = _extract_urls(text, grounding_urls)
    except Exception as exc:
        # Masalan 429 (kvota tugagan): Gemini'siz, DuckDuckGo orqali qidiramiz.
        logger.warning("Gemini Google qidiruvi ishlamadi (%s); DuckDuckGo ishlatiladi", str(exc)[:120])
    if not candidates:
        candidates = await _duckduckgo_candidates(identification)
    if not candidates:
        return None

    keys = _title_keys(identification)
    if not keys:
        return None
    logger.info("O'zbekcha havola nomzodlari (%d): %s", len(candidates), candidates)

    timeout = aiohttp.ClientTimeout(total=15)
    async with aiohttp.ClientSession(headers=_HEADERS, timeout=timeout) as session:
        results = await asyncio.gather(
            *(_verify_page(session, url, keys, identification.year) for url in candidates)
        )

    # Natijalar Gemini bergan tartibda: birinchi tasdiqlangan havola qaytariladi.
    for verified in results:
        if verified:
            return verified
    logger.info("No verified Uzbek page among %d candidates", len(candidates))
    return None
