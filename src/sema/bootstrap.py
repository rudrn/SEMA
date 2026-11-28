import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sema.application.process import MathExecutor
from sema.application.run_manager import RunManager
from sema.config import Settings
from sema.llm.base import Provider
from sema.storage.database import acquire_scheduler, open_database
from sema.storage.repository import SQLiteRepository


@asynccontextmanager
async def running_manager(
    settings: Settings,
    *,
    provider: Provider | None = None,
    math: MathExecutor | None = None,
) -> AsyncIterator[RunManager]:
    engine = await asyncio.to_thread(open_database, settings)
    lease = None
    manager = RunManager(
        SQLiteRepository(engine), settings, provider=provider, math=math
    )
    try:
        lease = await asyncio.to_thread(acquire_scheduler, engine)
        await manager.start()
        yield manager
    finally:
        try:
            await manager.close()
        finally:
            if lease is not None:
                await asyncio.to_thread(lease.close)
            await asyncio.to_thread(engine.dispose)
