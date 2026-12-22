from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS movie_meta (
    code TEXT PRIMARY KEY,
    genres TEXT DEFAULT '',
    country TEXT DEFAULT '',
    director TEXT DEFAULT '',
    cast_text TEXT DEFAULT '',
    description TEXT DEFAULT '',
    runtime_min INTEGER,
    year INTEGER,
    tags TEXT DEFAULT '',
    updated_at TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS rec_sessions (
    user_id INTEGER PRIMARY KEY,
    data_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS rec_usage (
    user_id INTEGER NOT NULL,
    day TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, day)
);

CREATE TABLE IF NOT EXISTS movie_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    profile_json TEXT DEFAULT '{}',
    note TEXT DEFAULT '',
    status TEXT DEFAULT 'open',
    created_at TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS movie_request_subscribers (
    request_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    PRIMARY KEY (request_id, user_id)
);
"""


class RecommenderStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_done = False
        self._init_lock = asyncio.Lock()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    async def _ensure_schema(self) -> None:
        if self._init_done:
            return
        async with self._init_lock:
            if self._init_done:
                return

            def _run() -> None:
                with closing(self._connect()) as conn:
                    conn.executescript(_SCHEMA)
                    conn.commit()

            await asyncio.to_thread(_run)
            self._init_done = True

    # ── movie_meta ─────────────────────────────────────────────────
    async def save_meta(
        self,
        code: str,
        *,
        genres: str = "",
        country: str = "",
        director: str = "",
        cast_text: str = "",
        description: str = "",
        runtime_min: int | None = None,
        year: int | None = None,
        tags: str = "",
    ) -> None:
        await self._ensure_schema()
        now = datetime.now(timezone.utc).isoformat()
        code = str(code)

        def _run() -> None:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT genres, country, director, cast_text, description, "
                    "runtime_min, year, tags FROM movie_meta WHERE code = ?",
                    (code,),
                ).fetchone()
                if row:
                    genres_v = genres if genres else (row["genres"] or "")
                    country_v = country if country else (row["country"] or "")
                    director_v = director if director else (row["director"] or "")
                    cast_v = cast_text if cast_text else (row["cast_text"] or "")
                    desc_v = description if description else (row["description"] or "")
                    runtime_v = (
                        runtime_min if runtime_min is not None else row["runtime_min"]
                    )
                    year_v = year if year is not None else row["year"]
                    tags_v = tags if tags else (row["tags"] or "")
                else:
                    genres_v, country_v, director_v = genres, country, director
                    cast_v, desc_v = cast_text, description
                    runtime_v, year_v, tags_v = runtime_min, year, tags

                conn.execute(
                    """
                    INSERT INTO movie_meta
                        (code, genres, country, director, cast_text, description,
                         runtime_min, year, tags, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(code) DO UPDATE SET
                        genres=excluded.genres,
                        country=excluded.country,
                        director=excluded.director,
                        cast_text=excluded.cast_text,
                        description=excluded.description,
                        runtime_min=excluded.runtime_min,
                        year=excluded.year,
                        tags=excluded.tags,
                        updated_at=excluded.updated_at
                    """,
                    (
                        code,
                        genres_v or "",
                        country_v or "",
                        director_v or "",
                        cast_v or "",
                        desc_v or "",
                        runtime_v,
                        year_v,
                        tags_v or "",
                        now,
                    ),
                )
                conn.commit()

        await asyncio.to_thread(_run)

    # ── Katalog ────────────────────────────────────────────────────
    async def load_catalog(
        self,
        *,
        only_missing_meta: bool = False,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """movies + movie_meta JOIN. only_missing_meta=True → janri/tavsifi bo'shlar."""
        await self._ensure_schema()

        def _run() -> list[dict[str, Any]]:
            with closing(self._connect()) as conn:
                try:
                    cols_info = conn.execute("PRAGMA table_info(movies)").fetchall()
                except Exception as exc:
                    logger.warning("movies jadvali o'qilmadi: %s", exc)
                    return []

                cols = [r[1] for r in cols_info]
                if not cols or "code" not in cols:
                    logger.warning("movies jadvalida code ustuni yo'q: %s", cols)
                    return []

                title_col = (
                    "title"
                    if "title" in cols
                    else ("name" if "name" in cols else None)
                )
                year_col = "year" if "year" in cols else None

                title_expr = f"m.{title_col}" if title_col else "CAST(m.code AS TEXT)"
                year_expr = f"m.{year_col}" if year_col else "NULL"

                sql = f"""
                    SELECT CAST(m.code AS TEXT) AS code,
                           {title_expr} AS title,
                           {year_expr} AS year,
                           COALESCE(mm.genres, '') AS genres,
                           COALESCE(mm.country, '') AS country,
                           COALESCE(mm.director, '') AS director,
                           COALESCE(mm.cast_text, '') AS cast_text,
                           COALESCE(mm.description, '') AS description,
                           mm.runtime_min AS runtime_min,
                           COALESCE(mm.year, {year_expr}) AS meta_year,
                           COALESCE(mm.tags, '') AS tags
                    FROM movies m
                    LEFT JOIN movie_meta mm ON mm.code = CAST(m.code AS TEXT)
                """
                if only_missing_meta:
                    sql += """
                        WHERE mm.code IS NULL
                           OR (
                                TRIM(COALESCE(mm.genres, '')) = ''
                            AND TRIM(COALESCE(mm.description, '')) = ''
                            AND COALESCE(mm.tags, '') NOT LIKE '%enrich_tried%'
                           )
                    """
                sql += " ORDER BY m.code DESC LIMIT ?"
                try:
                    rows = conn.execute(sql, (int(limit),)).fetchall()
                except Exception as exc:
                    logger.exception("load_catalog SQL xato: %s", exc)
                    return []

                out: list[dict[str, Any]] = []
                for r in rows:
                    d = dict(r)
                    if d.get("meta_year") and not d.get("year"):
                        d["year"] = d["meta_year"]
                    out.append(d)
                return out

        return await asyncio.to_thread(_run)

    # ── Kunlik limit ───────────────────────────────────────────────
    async def get_daily_usage(self, user_id: int) -> int:
        await self._ensure_schema()
        day = date.today().isoformat()

        def _run() -> int:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT count FROM rec_usage WHERE user_id = ? AND day = ?",
                    (user_id, day),
                ).fetchone()
                return int(row["count"]) if row else 0

        return await asyncio.to_thread(_run)

    async def bump_daily_usage(self, user_id: int) -> int:
        await self._ensure_schema()
        day = date.today().isoformat()

        def _run() -> int:
            with closing(self._connect()) as conn:
                conn.execute(
                    """
                    INSERT INTO rec_usage (user_id, day, count) VALUES (?, ?, 1)
                    ON CONFLICT(user_id, day) DO UPDATE SET count = count + 1
                    """,
                    (user_id, day),
                )
                conn.commit()
                row = conn.execute(
                    "SELECT count FROM rec_usage WHERE user_id = ? AND day = ?",
                    (user_id, day),
                ).fetchone()
                return int(row["count"]) if row else 1

        return await asyncio.to_thread(_run)

    # ── Sessiya ────────────────────────────────────────────────────
    async def create_session(self, user_id: int) -> dict[str, Any]:
        await self._ensure_schema()
        data = {
            "user_id": user_id,
            "q_index": 0,
            "answers": {},
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        await self.save_session(user_id, data)
        return data

    async def save_session(self, user_id: int, data: dict[str, Any]) -> None:
        await self._ensure_schema()
        now = datetime.now(timezone.utc).isoformat()

        def _run() -> None:
            with closing(self._connect()) as conn:
                conn.execute(
                    """
                    INSERT INTO rec_sessions (user_id, data_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(user_id) DO UPDATE SET
                        data_json = excluded.data_json,
                        updated_at = excluded.updated_at
                    """,
                    (user_id, json.dumps(data, ensure_ascii=False), now),
                )
                conn.commit()

        await asyncio.to_thread(_run)

    async def get_session(self, user_id: int) -> dict[str, Any] | None:
        await self._ensure_schema()

        def _run() -> dict[str, Any] | None:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT data_json FROM rec_sessions WHERE user_id = ?",
                    (user_id,),
                ).fetchone()
                if not row:
                    return None
                try:
                    return json.loads(row["data_json"] or "{}")
                except json.JSONDecodeError:
                    return None

        return await asyncio.to_thread(_run)

    async def clear_session(self, user_id: int) -> None:
        await self._ensure_schema()

        def _run() -> None:
            with closing(self._connect()) as conn:
                conn.execute(
                    "DELETE FROM rec_sessions WHERE user_id = ?", (user_id,)
                )
                conn.commit()

        await asyncio.to_thread(_run)

    # ── So‘rovlar ──────────────────────────────────────────────────
    async def add_movie_request(
        self,
        *,
        user_id: int,
        profile_json: dict[str, Any] | str,
        note: str = "",
    ) -> int:
        await self._ensure_schema()
        now = datetime.now(timezone.utc).isoformat()
        if isinstance(profile_json, dict):
            profile_s = json.dumps(profile_json, ensure_ascii=False)
        else:
            profile_s = str(profile_json)

        def _run() -> int:
            with closing(self._connect()) as conn:
                cur = conn.execute(
                    """
                    INSERT INTO movie_requests (user_id, profile_json, note, status, created_at)
                    VALUES (?, ?, ?, 'open', ?)
                    """,
                    (user_id, profile_s, note or "", now),
                )
                req_id = int(cur.lastrowid)
                conn.execute(
                    """
                    INSERT OR IGNORE INTO movie_request_subscribers (request_id, user_id)
                    VALUES (?, ?)
                    """,
                    (req_id, user_id),
                )
                conn.commit()
                return req_id

        return await asyncio.to_thread(_run)

    async def get_open_requests(self, limit: int = 20) -> list[dict[str, Any]]:
        await self._ensure_schema()

        def _run() -> list[dict[str, Any]]:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    """
                    SELECT id, user_id, profile_json, note, status, created_at
                    FROM movie_requests
                    WHERE status = 'open'
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                return [dict(r) for r in rows]

        return await asyncio.to_thread(_run)