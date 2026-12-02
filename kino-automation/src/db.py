from __future__ import annotations

import json
import secrets
import string
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite


@dataclass
class MovieRecord:
    """Stored movie entry served by our Telegram bot."""

    id: int
    code: str
    title: str
    year: int | None
    storage_chat_id: int
    storage_message_id: int
    source_url: str | None
    created_at: str


@dataclass
class MovieEpisodeRecord:
    """Individual episode or quality file attached to a movie/series code."""

    id: int
    movie_id: int
    season: int
    episode: int
    quality: str
    storage_chat_id: int
    storage_message_id: int
    created_at: str


@dataclass
class UserbotAccountRecord:
    """Linked Telegram userbot account stored for multi-account Asilmedia quota pooling."""

    id: int
    owner_admin_id: int
    phone: str
    label: str
    string_session: str
    is_active: bool
    cooldown_until: str | None
    daily_count: int
    last_used_date: str | None
    created_at: str


@dataclass
class JobRecord:
    """Pipeline job tracking a clip from the discussion group through approval & posting."""

    id: int
    file_unique_id: str
    clip_file_id: str
    group_chat_id: int
    group_message_id: int
    sender_id: int | None
    status: str  # pending_analysis | awaiting_approval | processing | published | rejected | failed
    gemini_json: str | None
    asilmedia_json: str | None
    movie_code: str | None
    admin_message_id: int | None
    error_message: str | None
    created_at: str


class Database:
    """Async SQLite persistence for movies and clip-processing jobs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._init_schema()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not connected")
        return self._conn

    async def _init_schema(self) -> None:
        await self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS movies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                code TEXT NOT NULL UNIQUE,
                title TEXT NOT NULL,
                year INTEGER,
                storage_chat_id INTEGER NOT NULL,
                storage_message_id INTEGER NOT NULL,
                source_url TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_unique_id TEXT NOT NULL UNIQUE,
                clip_file_id TEXT NOT NULL,
                group_chat_id INTEGER NOT NULL,
                group_message_id INTEGER NOT NULL,
                sender_id INTEGER,
                status TEXT NOT NULL,
                gemini_json TEXT,
                asilmedia_json TEXT,
                movie_code TEXT,
                admin_message_id INTEGER,
                error_message TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS movie_episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                movie_id INTEGER NOT NULL,
                season INTEGER NOT NULL DEFAULT 1,
                episode INTEGER NOT NULL DEFAULT 1,
                quality TEXT NOT NULL DEFAULT '720p',
                storage_chat_id INTEGER NOT NULL,
                storage_message_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (movie_id) REFERENCES movies(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS app_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS admins (
                user_id INTEGER PRIMARY KEY,
                added_by INTEGER,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS userbot_accounts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                owner_admin_id INTEGER NOT NULL,
                phone TEXT NOT NULL,
                label TEXT NOT NULL,
                string_session TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1,
                cooldown_until TEXT,
                daily_count INTEGER NOT NULL DEFAULT 0,
                last_used_date TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        await self.conn.commit()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    async def generate_unique_code(self, length: int = 6) -> str:
        alphabet = string.digits
        for _ in range(25):
            candidate = "".join(secrets.choice(alphabet) for _ in range(length))
            if not candidate.startswith("0") and await self.get_movie_by_code(candidate) is None:
                return candidate
        raise RuntimeError("Failed to generate unique movie code")

    async def get_next_sequential_code(self, min_start: int = 1032) -> int:
        """Return the next unused integer code >= min_start, persisted in app_state."""
        async with self.conn.execute(
            "SELECT value FROM app_state WHERE key = 'next_movie_code'"
        ) as cur:
            row = await cur.fetchone()
        candidate = max(min_start, int(row[0])) if row else min_start
        while await self.get_movie_by_code(str(candidate)) is not None:
            candidate += 1
        return candidate

    async def set_next_sequential_code(self, next_code: int) -> None:
        await self.conn.execute(
            """
            INSERT INTO app_state (key, value) VALUES ('next_movie_code', ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (str(next_code),),
        )
        await self.conn.commit()

    @staticmethod
    def _today_key() -> str:
        return f"asil_daily_{datetime.now(timezone.utc).strftime('%Y-%m-%d')}"

    async def get_daily_asilmedia_count(self) -> int:
        key = self._today_key()
        async with self.conn.execute("SELECT value FROM app_state WHERE key = ?", (key,)) as cur:
            row = await cur.fetchone()
            return int(row[0]) if row else 0

    async def increment_daily_asilmedia_count(self, delta: int = 1) -> int:
        key = self._today_key()
        current = await self.get_daily_asilmedia_count()
        new_val = current + delta
        await self.conn.execute(
            """
            INSERT INTO app_state (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, str(new_val)),
        )
        await self.conn.commit()
        return new_val

    async def add_admin(self, user_id: int, added_by: int | None = None) -> bool:
        async with self.conn.execute("SELECT 1 FROM admins WHERE user_id = ?", (user_id,)) as cur:
            if await cur.fetchone() is not None:
                return False
        await self.conn.execute(
            "INSERT INTO admins (user_id, added_by, created_at) VALUES (?, ?, ?)",
            (user_id, added_by, self._now_iso()),
        )
        await self.conn.commit()
        return True

    async def remove_admin(self, user_id: int) -> bool:
        cursor = await self.conn.execute("DELETE FROM admins WHERE user_id = ?", (user_id,))
        await self.conn.commit()
        return cursor.rowcount > 0

    async def list_extra_admins(self) -> list[int]:
        async with self.conn.execute("SELECT user_id FROM admins ORDER BY created_at ASC") as cur:
            rows = await cur.fetchall()
            return [int(row[0]) for row in rows]

    async def get_all_admin_ids(self, base_admin_ids: list[int]) -> list[int]:
        extra = await self.list_extra_admins()
        return list(dict.fromkeys([*base_admin_ids, *extra]))

    @staticmethod
    def _row_to_userbot_account(row: aiosqlite.Row) -> UserbotAccountRecord:
        data = dict(row)
        data["is_active"] = bool(data["is_active"])
        return UserbotAccountRecord(**data)

    async def add_userbot_account(
        self,
        *,
        owner_admin_id: int,
        phone: str,
        label: str,
        string_session: str,
    ) -> UserbotAccountRecord:
        now = self._now_iso()
        async with self.conn.execute(
            "SELECT id FROM userbot_accounts WHERE phone = ?", (phone,)
        ) as cur:
            existing = await cur.fetchone()
        if existing is not None:
            account_id = int(existing[0])
            await self.conn.execute(
                """
                UPDATE userbot_accounts
                SET owner_admin_id = ?, label = ?, string_session = ?, is_active = 1, cooldown_until = NULL
                WHERE id = ?
                """,
                (owner_admin_id, label, string_session, account_id),
            )
            await self.conn.commit()
        else:
            cursor = await self.conn.execute(
                """
                INSERT INTO userbot_accounts (
                    owner_admin_id, phone, label, string_session, is_active, created_at
                ) VALUES (?, ?, ?, ?, 1, ?)
                """,
                (owner_admin_id, phone, label, string_session, now),
            )
            await self.conn.commit()
            account_id = int(cursor.lastrowid)

        async with self.conn.execute(
            "SELECT * FROM userbot_accounts WHERE id = ?", (account_id,)
        ) as cur:
            row = await cur.fetchone()
            assert row is not None
            return self._row_to_userbot_account(row)

    async def list_userbot_accounts(self) -> list[UserbotAccountRecord]:
        async with self.conn.execute(
            "SELECT * FROM userbot_accounts WHERE is_active = 1 ORDER BY id ASC"
        ) as cur:
            rows = await cur.fetchall()
            return [self._row_to_userbot_account(r) for r in rows]

    async def remove_userbot_account(self, account_id: int) -> bool:
        cursor = await self.conn.execute(
            "DELETE FROM userbot_accounts WHERE id = ?", (account_id,)
        )
        await self.conn.commit()
        return cursor.rowcount > 0

    async def set_userbot_cooldown(self, account_id: int, cooldown_until_iso: str | None) -> None:
        await self.conn.execute(
            "UPDATE userbot_accounts SET cooldown_until = ? WHERE id = ?",
            (cooldown_until_iso, account_id),
        )
        await self.conn.commit()

    async def record_userbot_usage(self, account_id: int, delta: int = 1) -> int:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        async with self.conn.execute(
            "SELECT daily_count, last_used_date FROM userbot_accounts WHERE id = ?",
            (account_id,),
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return 0
        prev_count = int(row["daily_count"]) if row["last_used_date"] == today else 0
        new_count = prev_count + delta
        await self.conn.execute(
            "UPDATE userbot_accounts SET daily_count = ?, last_used_date = ? WHERE id = ?",
            (new_count, today, account_id),
        )
        await self.conn.commit()
        return new_count

    async def create_job(
        self,
        file_unique_id: str,
        clip_file_id: str,
        group_chat_id: int,
        group_message_id: int,
        sender_id: int | None,
    ) -> JobRecord | None:
        """Create a new job if file_unique_id hasn't been seen before; return None on duplicate."""
        existing = await self.get_job_by_file_unique_id(file_unique_id)
        if existing is not None:
            return None
        now = self._now_iso()
        cursor = await self.conn.execute(
            """
            INSERT INTO jobs (
                file_unique_id, clip_file_id, group_chat_id, group_message_id,
                sender_id, status, created_at
            ) VALUES (?, ?, ?, ?, ?, 'pending_analysis', ?)
            """,
            (file_unique_id, clip_file_id, group_chat_id, group_message_id, sender_id, now),
        )
        await self.conn.commit()
        return await self.get_job(cursor.lastrowid)

    async def get_job(self, job_id: int) -> JobRecord | None:
        async with self.conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)) as cur:
            row = await cur.fetchone()
            return JobRecord(**dict(row)) if row else None

    async def get_job_by_file_unique_id(self, file_unique_id: str) -> JobRecord | None:
        async with self.conn.execute(
            "SELECT * FROM jobs WHERE file_unique_id = ?", (file_unique_id,)
        ) as cur:
            row = await cur.fetchone()
            return JobRecord(**dict(row)) if row else None

    async def update_job(
        self,
        job_id: int,
        *,
        status: str | None = None,
        gemini_data: dict[str, Any] | None = None,
        asilmedia_data: dict[str, Any] | None = None,
        movie_code: str | None = None,
        admin_message_id: int | None = None,
        error_message: str | None = None,
    ) -> None:
        fields: list[str] = []
        params: list[Any] = []
        if status is not None:
            fields.append("status = ?")
            params.append(status)
        if gemini_data is not None:
            fields.append("gemini_json = ?")
            params.append(json.dumps(gemini_data, ensure_ascii=False))
        if asilmedia_data is not None:
            fields.append("asilmedia_json = ?")
            params.append(json.dumps(asilmedia_data, ensure_ascii=False))
        if movie_code is not None:
            fields.append("movie_code = ?")
            params.append(movie_code)
        if admin_message_id is not None:
            fields.append("admin_message_id = ?")
            params.append(admin_message_id)
        if error_message is not None:
            fields.append("error_message = ?")
            params.append(error_message)
        if not fields:
            return
        params.append(job_id)
        await self.conn.execute(
            f"UPDATE jobs SET {', '.join(fields)} WHERE id = ?",
            params,
        )
        await self.conn.commit()

    async def save_movie(
        self,
        *,
        title: str,
        year: int | None,
        storage_chat_id: int,
        storage_message_id: int,
        source_url: str | None = None,
        code: str | None = None,
    ) -> MovieRecord:
        movie_code = code or await self.generate_unique_code()
        now = self._now_iso()
        cursor = await self.conn.execute(
            """
            INSERT INTO movies (
                code, title, year, storage_chat_id, storage_message_id, source_url, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (movie_code, title, year, storage_chat_id, storage_message_id, source_url, now),
        )
        await self.conn.commit()
        async with self.conn.execute("SELECT * FROM movies WHERE id = ?", (cursor.lastrowid,)) as cur:
            row = await cur.fetchone()
            assert row is not None
            return MovieRecord(**dict(row))

    async def get_movie_by_code(self, code: str) -> MovieRecord | None:
        async with self.conn.execute("SELECT * FROM movies WHERE code = ?", (code,)) as cur:
            row = await cur.fetchone()
            return MovieRecord(**dict(row)) if row else None

    async def search_movies(self, query: str, limit: int = 10) -> list[MovieRecord]:
        like = f"%{query.strip()}%"
        async with self.conn.execute(
            "SELECT * FROM movies WHERE title LIKE ? ORDER BY id DESC LIMIT ?",
            (like, limit),
        ) as cur:
            rows = await cur.fetchall()
            return [MovieRecord(**dict(row)) for row in rows]

    async def add_movie_episode(
        self,
        *,
        movie_id: int,
        season: int,
        episode: int,
        quality: str,
        storage_chat_id: int,
        storage_message_id: int,
    ) -> MovieEpisodeRecord:
        now = self._now_iso()
        cursor = await self.conn.execute(
            """
            INSERT INTO movie_episodes (
                movie_id, season, episode, quality, storage_chat_id, storage_message_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (movie_id, season, episode, quality, storage_chat_id, storage_message_id, now),
        )
        await self.conn.commit()
        async with self.conn.execute(
            "SELECT * FROM movie_episodes WHERE id = ?", (cursor.lastrowid,)
        ) as cur:
            row = await cur.fetchone()
            assert row is not None
            return MovieEpisodeRecord(**dict(row))

    async def get_movie_episodes(self, movie_id: int) -> list[MovieEpisodeRecord]:
        async with self.conn.execute(
            "SELECT * FROM movie_episodes WHERE movie_id = ? ORDER BY season ASC, episode ASC, id ASC",
            (movie_id,),
        ) as cur:
            rows = await cur.fetchall()
            return [MovieEpisodeRecord(**dict(row)) for row in rows]

    async def get_stats(self) -> dict[str, int]:
        async with self.conn.execute("SELECT COUNT(*) FROM movies") as cur:
            movies_count = int((await cur.fetchone())[0])
        async with self.conn.execute("SELECT COUNT(*) FROM jobs") as cur:
            jobs_total = int((await cur.fetchone())[0])
        async with self.conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE status = 'published'"
        ) as cur:
            jobs_published = int((await cur.fetchone())[0])
        return {
            "movies": movies_count,
            "jobs_total": jobs_total,
            "jobs_published": jobs_published,
        }
