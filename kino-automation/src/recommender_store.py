from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS movie_meta (
    code TEXT PRIMARY KEY,
    genres TEXT NOT NULL DEFAULT '',
    country TEXT NOT NULL DEFAULT '',
    director TEXT NOT NULL DEFAULT '',
    cast_text TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    tags TEXT NOT NULL DEFAULT '',
    runtime_min INTEGER,
    year INTEGER,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS rec_sessions (
    user_id INTEGER PRIMARY KEY,
    state_json TEXT NOT NULL,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS rec_usage (
    user_id INTEGER NOT NULL,
    day TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, day)
);
CREATE TABLE IF NOT EXISTS movie_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    title_en TEXT NOT NULL DEFAULT '',
    year INTEGER,
    why TEXT NOT NULL DEFAULT '',
    count INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'pending',
    job_id INTEGER,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS movie_request_subscribers (
    request_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    PRIMARY KEY (request_id, user_id)
);
"""


@dataclass
class RequestResult:
    id: int
    is_new: bool
    count: int
    status: str


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RecommenderStore:
    """
    Tavsiya tizimi uchun alohida jadvallar (db.py ga tegmaydi).
    Asosiy `movies` jadvalidan faqat o'qiydi.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self._ready = False
        self._lock = asyncio.Lock()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        return conn

    def _with_conn(self, fn: Any) -> Any:
        conn = self._connect()
        try:
            result = fn(conn)
            conn.commit()
            return result
        finally:
            conn.close()

    async def _run(self, fn: Any) -> Any:
        await self.ensure()
        return await asyncio.to_thread(self._with_conn, fn)

    async def ensure(self) -> None:
        if self._ready:
            return
        async with self._lock:
            if self._ready:
                return
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(self._with_conn, lambda c: c.executescript(_SCHEMA))
            self._ready = True

    # ------------------------------------------------------------------ movie meta
    async def save_meta(
        self,
        code: str,
        *,
        genres: str = "",
        country: str = "",
        director: str = "",
        cast_text: str = "",
        description: str = "",
        tags: str = "",
        runtime_min: int | None = None,
        year: int | None = None,
    ) -> None:
        """Kino ma'lumotini saqlaydi; bo'sh qiymatlar mavjud ma'lumotni o'chirmaydi."""
        code = str(code).strip()
        if not code:
            return

        def op(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO movie_meta(code, genres, country, director, cast_text, description, tags, runtime_min, year, updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(code) DO UPDATE SET
                    genres = CASE WHEN excluded.genres <> '' THEN excluded.genres ELSE movie_meta.genres END,
                    country = CASE WHEN excluded.country <> '' THEN excluded.country ELSE movie_meta.country END,
                    director = CASE WHEN excluded.director <> '' THEN excluded.director ELSE movie_meta.director END,
                    cast_text = CASE WHEN excluded.cast_text <> '' THEN excluded.cast_text ELSE movie_meta.cast_text END,
                    description = CASE WHEN excluded.description <> '' THEN excluded.description ELSE movie_meta.description END,
                    tags = CASE WHEN excluded.tags <> '' THEN excluded.tags ELSE movie_meta.tags END,
                    runtime_min = COALESCE(excluded.runtime_min, movie_meta.runtime_min),
                    year = COALESCE(excluded.year, movie_meta.year),
                    updated_at = excluded.updated_at
                """,
                (code, genres, country, director, cast_text, description, tags, runtime_min, year, _now()),
            )

        await self._run(op)

    @staticmethod
    def _movie_columns(conn: sqlite3.Connection) -> dict[str, str | None]:
        cols = {row["name"].lower() for row in conn.execute("PRAGMA table_info(movies)")}
        if not cols:
            raise RuntimeError("`movies` jadvali topilmadi")
        code_col = next((c for c in ("code", "movie_code") if c in cols), None)
        if code_col is None or "title" not in cols:
            raise RuntimeError("`movies` jadvalida `code` yoki `title` ustuni yo'q")
        return {
            "id": "id" if "id" in cols else None,
            "title": "title",
            "code": code_col,
            "year": "year" if "year" in cols else None,
        }

    async def load_catalog(self, *, only_missing_meta: bool = False, limit: int | None = None) -> list[dict[str, Any]]:
        """Bazadagi kinolar + ularning ma'lumotlari (bo'lsa)."""

        def op(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            c = self._movie_columns(conn)
            year_sql = f"m.{c['year']}" if c["year"] else "NULL"
            id_sql = f"m.{c['id']}" if c["id"] else "m.rowid"
            where = f"m.{c['code']} IS NOT NULL AND CAST(m.{c['code']} AS TEXT) <> ''"
            if only_missing_meta:
                where += (
                    " AND (mm.code IS NULL OR (mm.genres = '' AND mm.description = '' "
                    "AND mm.tags NOT LIKE '%enrich_tried%'))"
                )
            sql = f"""
                SELECT {id_sql} AS movie_id, m.{c['title']} AS title, {year_sql} AS year,
                       CAST(m.{c['code']} AS TEXT) AS code,
                       COALESCE(mm.genres,'') AS genres, COALESCE(mm.country,'') AS country,
                       COALESCE(mm.director,'') AS director, COALESCE(mm.cast_text,'') AS cast_text,
                       COALESCE(mm.description,'') AS description, COALESCE(mm.tags,'') AS tags,
                       mm.runtime_min AS runtime_min, mm.year AS meta_year
                FROM movies m
                LEFT JOIN movie_meta mm ON mm.code = CAST(m.{c['code']} AS TEXT)
                WHERE {where}
                ORDER BY {id_sql} DESC
            """
            if limit:
                sql += f" LIMIT {int(limit)}"
            return [dict(row) for row in conn.execute(sql)]

        return await self._run(op)

    # ------------------------------------------------------------------ sessions & limits
    async def load_session(self, user_id: int) -> dict[str, Any] | None:
        def op(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute("SELECT state_json FROM rec_sessions WHERE user_id=?", (user_id,)).fetchone()
            if not row:
                return None
            try:
                return json.loads(row["state_json"])
            except ValueError:
                return None

        return await self._run(op)

    async def save_session(self, user_id: int, state: dict[str, Any]) -> None:
        payload = json.dumps(state, ensure_ascii=False)

        def op(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO rec_sessions(user_id, state_json, updated_at) VALUES (?,?,?) "
                "ON CONFLICT(user_id) DO UPDATE SET state_json=excluded.state_json, updated_at=excluded.updated_at",
                (user_id, payload, _now()),
            )

        await self._run(op)

    async def delete_session(self, user_id: int) -> None:
        await self._run(lambda conn: conn.execute("DELETE FROM rec_sessions WHERE user_id=?", (user_id,)))

    async def try_use_session(self, user_id: int, limit: int) -> tuple[bool, int]:
        """Kunlik limit: ruxsat bo'lsa hisoblagichni oshiradi. (ruxsat, bugungi_jami) qaytaradi."""
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        def op(conn: sqlite3.Connection) -> tuple[bool, int]:
            row = conn.execute("SELECT count FROM rec_usage WHERE user_id=? AND day=?", (user_id, day)).fetchone()
            used = int(row["count"]) if row else 0
            if limit > 0 and used >= limit:
                return False, used
            conn.execute(
                "INSERT INTO rec_usage(user_id, day, count) VALUES (?,?,1) "
                "ON CONFLICT(user_id, day) DO UPDATE SET count = count + 1",
                (user_id, day),
            )
            return True, used + 1

        return await self._run(op)

    # ------------------------------------------------------------------ requests
    async def upsert_request(
        self,
        *,
        key: str,
        title: str,
        title_en: str,
        year: int | None,
        why: str,
        user_id: int,
    ) -> RequestResult:
        def op(conn: sqlite3.Connection) -> RequestResult:
            row = conn.execute("SELECT id, count, status FROM movie_requests WHERE key=?", (key,)).fetchone()
            if row is None:
                cur = conn.execute(
                    "INSERT INTO movie_requests(key, title, title_en, year, why, count, status, created_at) "
                    "VALUES (?,?,?,?,?,1,'pending',?)",
                    (key, title, title_en, year, why, _now()),
                )
                req_id = int(cur.lastrowid)
                conn.execute("INSERT OR IGNORE INTO movie_request_subscribers VALUES (?,?)", (req_id, user_id))
                return RequestResult(req_id, True, 1, "pending")
            req_id, count, status = int(row["id"]), int(row["count"]), row["status"]
            cur = conn.execute("INSERT OR IGNORE INTO movie_request_subscribers VALUES (?,?)", (req_id, user_id))
            if cur.rowcount:
                count += 1
                conn.execute("UPDATE movie_requests SET count=? WHERE id=?", (count, req_id))
            return RequestResult(req_id, False, count, status)

        return await self._run(op)

    async def get_request(self, request_id: int) -> dict[str, Any] | None:
        def op(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute("SELECT * FROM movie_requests WHERE id=?", (request_id,)).fetchone()
            return dict(row) if row else None

        return await self._run(op)

    async def set_request_job(self, request_id: int, job_id: int) -> None:
        await self._run(lambda conn: conn.execute("UPDATE movie_requests SET job_id=? WHERE id=?", (job_id, request_id)))

    async def set_request_status(self, request_id: int, status: str) -> None:
        await self._run(lambda conn: conn.execute("UPDATE movie_requests SET status=? WHERE id=?", (status, request_id)))

    async def pending_requests(self) -> list[dict[str, Any]]:
        def op(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            return [dict(r) for r in conn.execute("SELECT * FROM movie_requests WHERE status='pending'")]

        return await self._run(op)

    async def subscribers(self, request_id: int) -> list[int]:
        def op(conn: sqlite3.Connection) -> list[int]:
            rows = conn.execute("SELECT user_id FROM movie_request_subscribers WHERE request_id=?", (request_id,))
            return [int(r["user_id"]) for r in rows]

        return await self._run(op)