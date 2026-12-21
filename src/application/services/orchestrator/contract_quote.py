"""Consulta antecipada de propostas sem acesso ao executor."""

import asyncio
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from typing import Any


@asynccontextmanager
async def prefetch_pair[T](
    read: Callable[[], Coroutine[Any, Any, T]], *, pending_settlement: bool
) -> AsyncIterator[asyncio.Task[T] | None]:
    """Sobrepõe a consulta à liquidação e recolhe a tarefa em qualquer saída."""
    task = asyncio.create_task(read()) if pending_settlement else None
    try:
        yield task
    finally:
        if task is not None:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
