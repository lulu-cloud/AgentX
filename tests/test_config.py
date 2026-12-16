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
