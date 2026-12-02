from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from urllib.parse import parse_qs, quote, urljoin, urlparse

import aiohttp
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

_MOVIE_ID_RE = re.compile(r"/(\d+)-[^/]+\.html$")
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_TME_START_RE = re.compile(r"https?://t\.me/([A-Za-z0-9_]+)\?start=([A-Za-z0-9_-]+)")
_TG_PATH_RE = re.compile(r'path_full["\']?\s*:\s*["\']\\?/([A-Za-z0-9_]+)\?start=([A-Za-z0-9_-]+)["\']')


@dataclass
class AsilmediaSearchResult:
    """Single movie result parsed from Asilmedia search."""

    movie_id: str | None
    title: str
    url: str
    year: int | None
    score: float = 0.0


@dataclass
class BotDeepLink:
    """Telegram bot deep-link extracted from Asilmedia's yuklash.php redirect."""

    bot_username: str
    start_payload: str
    full_url: str


@dataclass
class AsilmediaMovieDetails:
    """Resolved download options for an Asilmedia movie page."""

    result: AsilmediaSearchResult
    bot_link: BotDeepLink | None
    direct_urls: list[str]
    poster_url: str | None = None


class AsilmediaClient:
    """Async HTTP client for searching asilmedia.org and resolving Telegram bot links."""

    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        )
    }

    def __init__(self, base_url: str = "https://asilmedia.org", timeout_sec: int = 20) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = aiohttp.ClientTimeout(total=timeout_sec)

    def build_search_url(self, query: str) -> str:
        return f"{self.base_url}/index.php?do=search&subaction=search&story={quote(query.strip())}"

    @staticmethod
    def extract_movie_id(url: str) -> str | None:
        match = _MOVIE_ID_RE.search(urlparse(url).path)
        return match.group(1) if match else None

    @staticmethod
    def extract_year(text: str) -> int | None:
        match = _YEAR_RE.search(text)
        return int(match.group(1)) if match else None

    @staticmethod
    def parse_search_html(
        html: str,
        base_url: str,
        query: str,
        preferred_year: int | None = None,
    ) -> list[AsilmediaSearchResult]:
        """Parse DLE search HTML from asilmedia.org into ranked movie results."""
        soup = BeautifulSoup(html, "html.parser")
        seen_urls: set[str] = set()
        results: list[AsilmediaSearchResult] = []
        query_tokens = [tok for tok in re.split(r"\W+", query.lower()) if len(tok) >= 2]

        for anchor in soup.find_all("a", href=True):
            href = urljoin(base_url, anchor["href"])
            if not href.startswith(base_url):
                continue
            movie_id = AsilmediaClient.extract_movie_id(href)
            if not movie_id or href in seen_urls:
                continue

            title = anchor.get_text(" ", strip=True)
            if not title or len(title) < 3:
                continue

            seen_urls.add(href)
            year = AsilmediaClient.extract_year(title) or AsilmediaClient.extract_year(href)
            lowered_title = title.lower()

            score = 0.0
            if query.lower().strip() in lowered_title:
                score += 5.0
            if query_tokens:
                matched = sum(1 for tok in query_tokens if tok in lowered_title)
                score += (matched / len(query_tokens)) * 4.0
            if preferred_year is not None and year == preferred_year:
                score += 3.0

            results.append(
                AsilmediaSearchResult(
                    movie_id=movie_id,
                    title=title,
                    url=href,
                    year=year,
                    score=score,
                )
            )

        results.sort(key=lambda item: item.score, reverse=True)
        return results

    @staticmethod
    def parse_tme_link(text_or_url: str) -> BotDeepLink | None:
        """Extract @bot_username and ?start=payload from a t.me URL or HTML snippet."""
        match = _TME_START_RE.search(text_or_url)
        if match:
            bot_username, payload = match.group(1), match.group(2)
            return BotDeepLink(
                bot_username=bot_username,
                start_payload=payload,
                full_url=f"https://t.me/{bot_username}?start={payload}",
            )

        parsed = urlparse(text_or_url)
        if parsed.netloc.lower() in {"t.me", "telegram.me"}:
            bot_username = parsed.path.strip("/").split("/")[0]
            start_vals = parse_qs(parsed.query).get("start")
            if bot_username and start_vals:
                payload = start_vals[0]
                return BotDeepLink(
                    bot_username=bot_username,
                    start_payload=payload,
                    full_url=f"https://t.me/{bot_username}?start={payload}",
                )

        path_match = _TG_PATH_RE.search(text_or_url)
        if path_match:
            bot_username, payload = path_match.group(1), path_match.group(2)
            return BotDeepLink(
                bot_username=bot_username,
                start_payload=payload,
                full_url=f"https://t.me/{bot_username}?start={payload}",
            )
        return None

    async def search_movies(
        self,
        queries: list[str],
        preferred_year: int | None = None,
        limit: int = 5,
    ) -> list[AsilmediaSearchResult]:
        """Search candidate titles concurrently on asilmedia.org and return deduplicated top hits."""
        dedup: dict[str, AsilmediaSearchResult] = {}
        clean_queries = [q.strip() for q in dict.fromkeys(queries) if q and q.strip()]
        if not clean_queries:
            return []

        async def _fetch_one(session: aiohttp.ClientSession, query: str) -> list[AsilmediaSearchResult]:
            url = self.build_search_url(query)
            try:
                async with session.get(url) as resp:
                    if resp.status != 200:
                        logger.warning("Asilmedia search status %s for %r", resp.status, query)
                        return []
                    html = await resp.text(errors="ignore")
                return self.parse_search_html(html, self.base_url, query, preferred_year)
            except Exception as exc:
                logger.warning("Asilmedia search failed for %r: %s", query, exc)
                return []

        async with aiohttp.ClientSession(headers=self.HEADERS, timeout=self.timeout) as session:
            batches = await asyncio.gather(*(_fetch_one(session, q) for q in clean_queries))

        for items in batches:
            for item in items:
                existing = dedup.get(item.url)
                if existing is None or item.score > existing.score:
                    dedup[item.url] = item

        ranked = sorted(dedup.values(), key=lambda item: item.score, reverse=True)
        relevant = [item for item in ranked if item.score > 0]
        return (relevant if relevant else ranked)[:limit]

    async def resolve_movie_details(self, result: AsilmediaSearchResult) -> AsilmediaMovieDetails:
        """Fetch movie page + yuklash.php redirect to get the Telegram bot deep-link and poster."""
        bot_link: BotDeepLink | None = None
        direct_urls: list[str] = []
        poster_url: str | None = None

        async with aiohttp.ClientSession(headers=self.HEADERS, timeout=self.timeout) as session:
            yuklash_urls: list[str] = []
            try:
                async with session.get(result.url) as resp:
                    if resp.status == 200:
                        html = await resp.text(errors="ignore")
                        soup = BeautifulSoup(html, "html.parser")
                        og_img = soup.find("meta", property="og:image")
                        if og_img and og_img.get("content"):
                            poster_url = urljoin(self.base_url, og_img["content"])
                        for anchor in soup.find_all("a", href=True):
                            href = urljoin(self.base_url, anchor["href"])
                            if "yuklash.php" in href:
                                yuklash_urls.append(href)
                            elif any(ext in href.lower() for ext in (".mp4", ".mkv")):
                                direct_urls.append(href)
                            elif "t.me/" in href and "start=" in href and bot_link is None:
                                bot_link = self.parse_tme_link(href)
            except Exception as exc:
                logger.warning("Failed to fetch movie page %s: %s", result.url, exc)

            if not yuklash_urls and result.movie_id:
                yuklash_urls.append(f"{self.base_url}/bot/yuklash.php?id={result.movie_id}")

            if bot_link is None:
                for yuklash_url in yuklash_urls:
                    try:
                        async with session.get(yuklash_url, allow_redirects=True) as resp:
                            bot_link = self.parse_tme_link(str(resp.url))
                            if bot_link is None:
                                body = await resp.text(errors="ignore")
                                bot_link = self.parse_tme_link(body)
                            if bot_link is not None:
                                break
                    except Exception as exc:
                        logger.warning("Failed to resolve yuklash link %s: %s", yuklash_url, exc)

        return AsilmediaMovieDetails(
            result=result,
            bot_link=bot_link,
            direct_urls=list(dict.fromkeys(direct_urls)),
            poster_url=poster_url,
        )
