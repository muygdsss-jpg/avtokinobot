from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Telegram Bot (Aiogram)
    bot_token: str
    bot_username: str
    # Kanal postlaridagi link va kino yuklanadigan asosiy public bot (masalan: UzKinoMov1eBot)
    public_bot_username: str | None = None
    upload_to_public_bot: bool = True
    # Public botga yuklash usuli: "agent" - Gemini bot menyusini o'zi boshqaradi (yangi menyularga moslashadi),
    # "legacy" - eski qat'iy qadamlar. (.env: PUBLIC_UPLOAD_MODE=agent)
    public_upload_mode: Literal["agent", "legacy"] = "agent"
    upload_agent_max_steps: int = 18
    next_movie_code: int = 1032

    # Telegram Userbot (Telethon)
    api_id: int
    api_hash: str
    telethon_session: str = "kino_userbot"
    telethon_string_session: str | None = None
    extra_userbot_sessions: list[str] = []

    # Chat & Channel IDs
    discussion_group_id: int
    target_channel_id: int
    storage_channel_id: int
    admin_ids: list[int]

    # Gemini API
    gemini_api_key: str
    gemini_model: str = "gemini-3.8-flash"
    # Zaxira Gemini API kalitlari (vergul bilan ajratiladi). Asosiy kalit kvotasi tugasa, avtomatik o'tadi.
    # .env: GEMINI_BACKUP_KEYS=AIzaSy...,AIzaSy...
    gemini_backup_keys: str = ""

    # Asilmedia
    asilmedia_base_url: str = "https://asilmedia.org"
    asilmedia_bot_username: str = "asilmediabot"
    preferred_quality: str = "720p"

    # Asilmediada topilmasa Google orqali o'zbekcha sahifa qidirish (.env: UZBEK_LINK_SEARCH=false bilan o'chiriladi)
    uzbek_link_search: bool = True

    # Avto rejimda: nomi shu darajadan (0..1) o'xshash bo'lsagina admin tasdig'isiz yuklanadi (.env: AUTO_MATCH_THRESHOLD=0.95). Shu darajadan past bo'lsa, natija «tavsiya» hisoblanadi
    auto_match_threshold: float = 0.95

    # Asilmedia boti «Biroz sekinroq» desa: necha soniya kutib, necha marta qayta uriniladi
    rate_limit_wait_sec: int = 65
    rate_limit_retries: int = 1  # userbot_client.py o'zi 3 marta kutib qayta urinadi; 1 = qo'shimcha urinish yo'q

    # Behavior & Paths
    work_mode: Literal["hybrid", "auto"] = "hybrid"
    temp_dir: Path = Path("temp_media")
    db_path: Path = Path("data/kino_bot.db")

# ── Kino tavsiya tizimi ──────────────────────────────────────────
    recommend_enabled: bool = True
    recommend_max_questions: int = 8
    recommend_daily_limit: int = 5
    recommend_results: int = 3
    recommend_ai_questions: bool = True

    @field_validator("admin_ids", mode="before")
    @classmethod
    def parse_admin_ids(cls, value: object) -> list[int]:
        if isinstance(value, int):
            return [value]
        if isinstance(value, list):
            return [int(v) for v in value]
        if isinstance(value, str):
            return [int(item.strip()) for item in value.split(",") if item.strip()]
        raise ValueError("admin_ids must be a comma-separated string or list of integers")

    @field_validator("extra_userbot_sessions", mode="before")
    @classmethod
    def parse_extra_sessions(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return []

    @field_validator("bot_username", "asilmedia_bot_username", "public_bot_username", mode="before")
    @classmethod
    def strip_at_prefix(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.lstrip("@").strip()
        return cleaned or None

    @field_validator("asilmedia_base_url", mode="before")
    @classmethod
    def strip_trailing_slash(cls, value: str) -> str:
        return value.rstrip("/")

    @property
    def gemini_backup_key_list(self) -> list[str]:
        raw = re.split(r"[,;\s]+", self.gemini_backup_keys or "")
        return [k for k in dict.fromkeys(raw) if k]

    def ensure_dirs(self) -> None:
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
