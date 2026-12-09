from __future__ import annotations

import re
from difflib import SequenceMatcher

# Barcha apostrof turlari (g'azab, g‘azab, gʻazab ...) bir xil ko'rinishga keltiriladi (olib tashlanadi).
_APOS_RE = re.compile(r"[ʻʼ‘’`´']")
# "+65", "1080p", "720p" kabi sayt teglari
_TAG_RE = re.compile(r"\b(?:2160|1440|1080|720|480|360)\s*p\b|\+\d+\b", re.IGNORECASE)
# Asilmedia sarlavhasida kino nomi tugab, "Uzbek tilida ..." boshlanadigan joy
_UZ_MARKER_RE = re.compile(r"\b(?:uzbek|ozbek)", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_LEADING_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+")


def normalize_name(text: str) -> str:
    """Lowercase, apostrofsiz, tinish belgilarsiz, bitta bo'shliqli ko'rinish."""
    text = _APOS_RE.sub("", text.lower())
    text = _PUNCT_RE.sub(" ", text)
    text = " ".join(text.split())
    return _LEADING_ARTICLE_RE.sub("", text)


def parse_site_title(title: str) -> tuple[list[str], int | None]:
    """
    Asilmedia sarlavhasidan kino nomlari va yilni ajratadi.

    "+65 1080p 720p Jek Richer 2 / Jack Reacher: Never Go Back 2016 Uzbek tilida ..."
        -> (["jek richer 2", "jack reacher never go back"], 2016)
    """
    text = _APOS_RE.sub("", title.lower())
    text = _TAG_RE.sub(" ", text)
    marker = _UZ_MARKER_RE.search(text)
    if marker and marker.start() > 0:
        text = text[: marker.start()]
    year_match = _YEAR_RE.search(text)
    year = int(year_match.group(1)) if year_match else None
    text = _YEAR_RE.sub(" ", text)
    names = [normalize_name(part) for part in text.split("/")]
    return [n for n in names if n], year


def _pair_score(query: str, candidate: str) -> float:
    if not query or not candidate:
        return 0.0
    q_tokens, c_tokens = set(query.split()), set(candidate.split())
    dice = 2 * len(q_tokens & c_tokens) / (len(q_tokens) + len(c_tokens))
    ratio = SequenceMatcher(None, query, candidate).ratio()
    score = max(dice, ratio)
    # Davomi raqami farq qilsa ("Jek Richer" va "Jek Richer 2") - bu boshqa kino.
    q_nums = {t for t in q_tokens if t.isdigit()}
    c_nums = {t for t in c_tokens if t.isdigit()}
    if q_nums != c_nums:
        score *= 0.5
    return score


def result_similarity(
    query_names: list[str],
    query_year: int | None,
    result_title: str,
    result_year: int | None = None,
) -> float:
    """0..1 oralig'ida: aniqlangan kino nomlari Asilmedia natijasiga qanchalik mos."""
    queries = [n for n in (normalize_name(q) for q in query_names if q) if n]
    candidates, title_year = parse_site_title(result_title)
    if not queries or not candidates:
        return 0.0

    best = max(_pair_score(q, c) for q in queries for c in candidates)

    year = title_year or result_year
    if query_year and year and abs(query_year - year) > 1:
        best *= 0.6
    return round(min(best, 1.0), 3)


_UZ_MARKER_ORIG_RE = re.compile(r"\b(?:uzbek|o['`ʻ‘’ʼ]?zbek)", re.IGNORECASE)


def has_uzbek_marker(title: str) -> bool:
    """Sarlavhada «Uzbek tilida / O'zbekcha tarjima» belgisi bormi."""
    return bool(_UZ_MARKER_RE.search(_APOS_RE.sub("", title.lower())))


def display_site_title(title: str) -> str:
    """Asilmedia sarlavhasini o'qishga qulay ko'rinishga keltiradi (teglar va «Uzbek tilida...» siz)."""
    text = _TAG_RE.sub(" ", title)
    marker = _UZ_MARKER_ORIG_RE.search(text)
    if marker and marker.start() > 0:
        text = text[: marker.start()]
    text = " ".join(text.split()).strip(" -–—:,;")
    return text or title.strip()


def is_exact_match(
    score: float,
    threshold: float,
    query_year: int | None,
    result_title: str,
    result_year: int | None = None,
) -> bool:
    """
    «Aniq o'sha kino»: nom yetarlicha mos, yil (ikkalasida ham bo'lsa) bir xil va
    sarlavhada o'zbek tili belgisi bor.
    """
    if score < threshold:
        return False
    _, title_year = parse_site_title(result_title)
    year = title_year or result_year
    if query_year and year and query_year != year:
        return False
    return has_uzbek_marker(result_title)
