import pytest
from pydantic import ValidationError

from agentx.config import load_settings


def test_unrelated_environment_does_not_change_defaults(monkeypatch):
    monkeypatch.delenv("AGENTX_LOG_LEVEL", raising=False)
    monkeypatch.setenv("LOG_LEVEL", "ERROR")
    assert load_settings().log_level == "INFO"


def test_reload_does_not_modify_previous_snapshot(monkeypatch):
    monkeypatch.setenv("AGENTX_LOG_LEVEL", "DEBUG")
    previous = load_settings()
    monkeypatch.setenv("AGENTX_LOG_LEVEL", "WARNING")
    assert previous.log_level == "DEBUG"
    assert load_settings().log_level == "WARNING"


@pytest.mark.parametrize("value", ["", "VERBOSE"])
def test_invalid_log_level_is_rejected(monkeypatch, value):
    monkeypatch.setenv("AGENTX_LOG_LEVEL", value)
    with pytest.raises(ValidationError) as exc:
        load_settings()
    assert exc.value.errors()[0]["loc"] == ("log_level",)


def test_observation_overrides(monkeypatch):
    monkeypatch.setenv("AGENTX_OBSERVABILITY_ENABLED", "false")
    monkeypatch.setenv("AGENTX_TRACE_QUEUE_CAPACITY", "23")
    monkeypatch.setenv("AGENTX_TRACE_EXPORT_TIMEOUT_MS", "10")
    monkeypatch.setenv("AGENTX_TRACE_CLOSE_TIMEOUT_MS", "20")
    settings = load_settings()
    assert not settings.observability_enabled
    assert settings.trace_queue_capacity == 23
    assert settings.trace_export_timeout_ms == 10
    assert settings.trace_close_timeout_ms == 20


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("OBSERVABILITY_ENABLED", "perhaps"),
        ("TRACE_QUEUE_CAPACITY", "0"),
        ("TRACE_QUEUE_CAPACITY", "4097"),
        ("TRACE_EXPORT_TIMEOUT_MS", "-1"),
        ("TRACE_CLOSE_TIMEOUT_MS", "30001"),
    ],
)
def test_unsafe_observation_config(monkeypatch, name, value):
    monkeypatch.setenv(f"AGENTX_{name}", value)
    with pytest.raises(ValidationError):
        load_settings()
