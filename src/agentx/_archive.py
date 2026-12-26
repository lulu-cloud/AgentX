"""Restricted local experiment artifacts, separate from structured operational logs."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO

from agentx.llm import ModelError, encode


def private_dir(path: Path) -> Path:
    if not path.is_absolute() or path.is_symlink():
        raise PermissionError("absolute private path required")
    path.mkdir(mode=0o700, exist_ok=True)
    status = path.stat()
    if status.st_uid != os.getuid() or status.st_mode & 0o077:
        raise PermissionError("private directory required")
    return path


def claim(directory: Path, limit: int) -> Path:
    """Reserve before launch. Never reuse a slot, including failures and hard kills."""
    for ordinal in range(1, limit + 1):
        slot = directory / f"{ordinal:03}"
        try:
            slot.mkdir(mode=0o700)
        except FileExistsError:
            continue
        return slot
    raise ModelError("budget")


@contextmanager
def exclusive(path: Path) -> Iterator[TextIO]:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        yield stream
        stream.flush()
        os.fsync(fd)


def preserve(path: Path, value: object) -> None:
    with exclusive(path) as stream:
        stream.write(encode(value) + "\n")
