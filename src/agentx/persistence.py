"""Async MySQL infrastructure. No global connections or implicit migrations."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr
from sqlalchemy import URL
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine


class DatabaseSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    host: str = Field(min_length=1)
    port: int = Field(ge=1, le=65535)
    database: str = Field(min_length=1)
    username: str = Field(min_length=1)
    password: SecretStr = Field(min_length=1)

    @classmethod
    def from_env(cls, role: Literal["app", "migration"]) -> "DatabaseSettings":
        prefix = {"app": "AGENTX_APP", "migration": "AGENTX_MIGRATION"}[role]
        return cls.model_validate(
            {
                "host": os.getenv("AGENTX_DB_HOST"),
                "port": os.getenv("AGENTX_DB_PORT"),
                "database": os.getenv("AGENTX_DB_NAME"),
                "username": os.getenv(f"{prefix}_USER"),
                "password": os.getenv(f"{prefix}_PASSWORD"),
            }
        )

    def url(self) -> URL:
        return URL.create(
            "mysql+asyncmy",
            username=self.username,
            password=self.password.get_secret_value(),
            host=self.host,
            port=self.port,
            database=self.database,
            query={"charset": "utf8mb4"},
        )


@asynccontextmanager
async def open_database(
    settings: DatabaseSettings, *, pool_size: int = 2, pool_timeout: float = 5
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Share a bounded pool. Use a separate factory.begin() per transaction."""
    if pool_size < 1 or pool_timeout <= 0:
        raise ValueError("pool_size and pool_timeout must be positive")
    engine = create_async_engine(
        settings.url(),
        pool_size=pool_size,
        max_overflow=0,
        pool_timeout=pool_timeout,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 5},
        hide_parameters=True,
    )
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()
