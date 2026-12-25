"""Process configuration. Importing this module performs no I/O."""

import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    observability_enabled: bool = True
    trace_queue_capacity: int = Field(default=64, ge=1, le=4096)
    trace_export_timeout_ms: int = Field(default=250, ge=1, le=30_000)
    trace_close_timeout_ms: int = Field(default=1000, ge=1, le=30_000)


def load_settings() -> Settings:
    """Read only explicitly supported AgentX environment variables."""
    return Settings.model_validate(
        {
            field: value
            for field in Settings.model_fields
            if (value := os.getenv(f"AGENTX_{field.upper()}")) is not None
        }
    )
