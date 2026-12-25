"""The CLI defaults to the bounded fake path, even with provider variables present."""

import sys

import httpx
import pytest

from agentx import evidence_demo


def test_cli_stays_offline(monkeypatch, capsys):
    def denied(*args, **kwargs):
        pytest.fail("real provider must never be selected without both explicit flags")

    monkeypatch.setattr(evidence_demo.OpenAIResponses, "from_env", denied)
    monkeypatch.setattr(httpx, "AsyncClient", denied)
    monkeypatch.setenv("AGENTX_MODEL", "unused")
    monkeypatch.setenv("AGENTX_OPENAI_API_KEY", "unused")
    monkeypatch.setenv("AGENTX_OBSERVABILITY_ENABLED", "true")
    monkeypatch.setenv("AGENTX_LOG_LEVEL", "INFO")
    monkeypatch.setattr(sys, "argv", ["demo", "--wrong-quote", "--trace"])
    evidence_demo.main()
    captured = capsys.readouterr()
    assert "Fake Model" in captured.out
    assert "8 条证据" in captured.out and "20 条历史评估" in captured.out
    assert "orders → H2 v2 unknown" in captured.out
    assert "现金流" in captured.out and "现金流" not in captured.err
    assert '"business_decision":"rejected"' in captured.err


@pytest.mark.parametrize(
    "flags",
    [
        ["--real"],
        ["--confirm-paid"],
        ["--real", "--confirm-paid", "--wrong-quote"],
        ["--real", "--confirm"],
    ],
)
def test_incomplete_configuration_exits_before_loading_any_values(monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["demo", *flags])
    monkeypatch.setattr(
        evidence_demo, "_main", lambda args: pytest.fail("must stop before setup")
    )
    with pytest.raises(SystemExit) as exit_info:
        evidence_demo.main()
    assert exit_info.value.code == 2
