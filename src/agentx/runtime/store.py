"""Atomic storage port for one bounded run aggregate. No live objects cross it."""

from collections.abc import Callable
from typing import Protocol

# Format v1 is canonical UTF-8 JSON. The infrastructure indexes these two flags.
# The core decides which runs have more work and which still owe reconciliation.
MAX_BYTES = 8 * 1024 * 1024


class InvalidCheckpoint(RuntimeError):
    """Unknown or inconsistent durable state. Stop and inspect, never start over."""


class StoreError(RuntimeError):
    """The transaction outcome may be unknown. Read the authoritative row again."""


class RunExists(RuntimeError):
    """The host already used this run identity. Check its original request."""


class RunStore(Protocol):
    """Scope is a digest supplied by a trusted application, times are UTC microseconds.

    Mutations see a current, exclusive read and DB time *after* acquiring the lock.
    Callbacks are synchronous and local. They may raise to abort the transaction.
    Return only after commit. Never retry on uncertain commit. No delete or upsert.
    A missing run, including a scope mismatch, raises KeyError.
    """

    async def create(self, scope: str, run_id: int, build: Callable[[int], dict]) -> None: ...

    async def read(self, scope: str, run_id: int) -> tuple[dict, int]: ...

    async def change[T](self, scope: str, run_id: int, edit: Callable[[dict, int], T]) -> T: ...

    async def discover(
        self, scope: str, *, after: int = 0, limit: int = 100, unsettled: bool = False
    ) -> tuple[int, ...]:
        """Ids in increasing order. Active runs by default, or those owing receipts."""
        ...
