"""Export local Telethon .session file into TELETHON_STRING_SESSION for cloud servers."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from telethon import TelegramClient
from telethon.sessions import StringSession

from src.config import Settings


async def main() -> None:
    settings = Settings()
    async with TelegramClient(settings.telethon_session, settings.api_id, settings.api_hash) as client:
        me = await client.get_me()
        exported = StringSession.save(client.session)
        print(f"Akkaunt: {getattr(me, 'first_name', '')} (@{getattr(me, 'username', None)})")
        print("\nQuyidagi qatorni server Environment Variables ga qo'ying:")
        print(f"TELETHON_STRING_SESSION={exported}")


if __name__ == "__main__":
    asyncio.run(main())
