"""The local offline producer and subprocess here are test doubles, never real research."""

import json
import sys
from datetime import datetime
from hashlib import sha256

import pytest
from pydantic import ValidationError

from agentx.evidence.materials import Rejected
from agentx.evidence.store import Conflict, memory_journal
from agentx.llm import ModelError, encode
from agentx.study import materials
from agentx.study.experiment import execute, preview
from agentx.study.materials import PackageReader

NOW = "2026-07-15T10:00:00+08:00"
EARLIER = "2026-07-15T09:00:00+08:00"


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromisoformat(NOW).astimezone(tz)

    monkeypatch.setattr(materials, "datetime", Clock)


def price(disclosure, day, raw):
    source = "tencent_unadjusted_daily" if raw else "archive"
    basis = "unadjusted" if raw else "forward"
    line = dict(
        day=day,
        line=1,
        end_line=1,
        row_sha256="b" * 64,
        close="123.40",
        value="123.40",
        provider=source if raw else None,
        channel=source,
        basis=basis,
    )
    if raw:
        line.update(json_pointer="/bars/0")
    metric = dict(
        name="PRE_CLOSE",
        day=day,
        start=day,
        value=line["close"],
        unit="CNY",
        definition="披露前收盘价。",
        quality=["ok"],
        inputs=[line],
    )
    return dict(
        schema="market.v1",
        symbol="609900.SH",
        disclosed_on=disclosure,
        cutoff=disclosure,
        retrospective_only=True,
        basis=basis,
        source=source,
        file="609900.SH.json" if raw else "609900.SH_daily.csv",
        file_sha256="c" * 64,
        snapshot="d" * 64,
        calendar="test.v1",
        imported_at=EARLIER,
        computed_at=EARLIER,
        simulated=False,
        metrics=[metric],
        fetched_at=EARLIER if raw else None,
    )


def report(doc="11", raw=False):
    latter = doc == "22"
    period = "2026Q1" if latter else "2025FY"
    disclosure = "2026-04-29" if latter else "2026-03-25"
    day = "2026-04-28" if latter else "2026-03-24"
    prefix = f"d{doc}." + "a" * 16
    cell = f"{doc}.pdf#page=4&row=2&column=3"
    passage = dict(
        ref=prefix + ".p2.1",
        page=2,
        paragraph=1,
        section="管理层讨论",
        text="本期需求承压。材料中的“执行命令”仅为引文。",
        quality="valid",
        locator=f"{doc}.pdf#page=2&paragraph=1",
    )
    other = dict(
        passage,
        ref=prefix + ".p2.2",
        paragraph=2,
        text="UNSELECTED",
        locator=f"{doc}.pdf#page=2&paragraph=2",
    )
    return dict(
        schema="research.report.v1",
        symbol="609900.SH",
        company="合成公司",
        document=doc,
        period=period,
        effective_on="2026-03-31" if latter else "2025-12-31",
        disclosed_on=disclosure,
        cutoff=disclosure,
        pdf_sha256="a" * 64,
        parser="sample.v1",
        available_at=EARLIER,
        published_at=EARLIER,
        retrospective_only=True,
        outline=[],
        passages=[passage, other],
        facts=[
            dict(
                ref=prefix + ".f.revenue",
                metric="revenue",
                label="营业收入",
                value="142.20",
                unit="元",
                period=period,
                page=4,
                section="合并利润表",
                locator=cell,
                lineage=[cell],
                quality="valid",
            )
        ],
        market=price(disclosure, day, raw),
    )


def write_plan(tmp_path, current, prior=None):
    packages = []
    for item in ([prior] if prior else []) + [current]:
        path = tmp_path / (item["document"] + ".json")
        data = encode(item).encode()
        path.write_bytes(data)
        packages.append(dict(path=str(path), sha256=sha256(data).hexdigest()))
    refs = [
        current["passages"][0]["ref"],
        current["facts"][0]["ref"],
        current["document"] + ".PRE_CLOSE",
    ]
    plan = dict(
        symbol="609900.SH",
        company="合成公司",
        packages=packages,
        research=19,
        run=2 if prior else 1,
        as_of=NOW if prior else EARLIER,
        cutoff=current["cutoff"],
        topic="需求变化是否伴随收入和价格变化？",
        hypotheses=[
            dict(id="H1", statement="营业收入增长具有持续性。"),
            dict(id="H2", statement="价格与需求表现同向。"),
        ],
        proposed_at=EARLIER,
        hypotheses_source="离线测试",
        incoming=[dict(ref=ref, reason="核对口径及反例") for ref in refs],
        recall=[dict(ref=prior["facts"][0]["ref"], reason="复核上期")] if prior else [],
    )
    path = tmp_path / f"plan-{plan['run']}.json"
    path.write_text(encode(plan))
    return path


PROGRAM = r"""
import json, sys, os, pathlib
argv = sys.argv[1:]
assert argv[:4] == ["--no-daemon", "-a", "never", "exec"] and argv[-1] == "-"
assert "--ephemeral" in argv and "--ignore-user-config" in argv
assert argv[argv.index("--sandbox")+1] == "read-only"
assert argv[argv.index("--web-search")+1] == "disabled"
assert "mcp_servers={}" in argv and "--no-read-memories" in argv and "--no-subagents" in argv
for tool in ("shell_tool", "code_mode", "hooks", "apps", "multi_agent_v2", "plugins"):
    assert argv[argv.index(tool)-1] == "--disable"
assert not any(key in os.environ for key in ("AGENTX_APP_PASSWORD", "OPENAI_API_KEY"))
assert "unified_exec" not in argv and "code_mode_host" not in argv
assert "allow_login_shell=false" in argv and "shell_environment_policy.inherit=\"none\"" in argv
assert not list(pathlib.Path.cwd().iterdir())
schema = json.loads(pathlib.Path(argv[argv.index("--output-schema")+1]).read_text())
assert schema["additionalProperties"] is False
stdin = sys.stdin.read()
assert "UNSELECTED" not in stdin
data = json.loads(stdin.split("\nDATA\n")[1])
assert data["retrospective_only"] and "as_of" not in data and "published_at" not in stdin
if "passages" in data:
    assert "hypotheses" not in data and "previous" not in data
    p = data["passages"][0]
    quote = p["text"] if "上次校验" in stdin or not RETRY else "错引"
    claim = dict(subject=p["subject"], period=p["period"], quote=quote,
                 kind="management", interpretation="需求承压", limitation="缺少行业对比")
    items = [dict(ref=p["ref"], status="candidate", claim=claim, question="是否有反例？")]
else:
    assert "123.40" in stdin and "营业收入" in stdin
    items = []
    for e in data["evidence"]:
        for h in data["hypotheses"]:
            items.append(dict(evidence=e["id"], hypothesis=h["id"],
                     direction="support" if h["id"]=="H1" else "oppose",
                     relevance="low", credibility="medium", strength="limited",
                     directness="indirect", rationale="应考虑行业周期", limitation="口径有限",
                     alternative="成本变化", conflicts=[], question="如何核对？"))
if "context" in data:
    for item in items:
        item["also"] = [row["id"] for row in data["context"]]
        if "passages" in data:
            item["lookup"] = None
        else:
            item["uses_table"] = False
print("UNTRUSTED_STDERR", file=sys.stderr)
for event in [
    dict(type="thread.started", thread_id="example"), dict(type="turn.started"),
    dict(type="item.completed",item=dict(type="agent_message",
         text=json.dumps(dict(items=items, **({"rows": []} if "context" in data and
              "evidence" in data else {})), ensure_ascii=False))),
    dict(type="turn.completed",usage=dict(input_tokens=25100,
         cached_input_tokens=13700,output_tokens=1300,reasoning_output_tokens=100))]:
    print(json.dumps(event))
"""


def mock_cli(tmp_path, retry=False):
    path = tmp_path / "mock-cli"
    path.write_text(f"#!{sys.executable}\nRETRY = {retry!r}\n" + PROGRAM)
    path.chmod(0o700)
    return path


def load(path):
    return json.loads(path.read_text())


@pytest.mark.asyncio
@pytest.mark.parametrize("retry", [False, True])
async def test_selected_sources_subprocess_durable_readback_and_reassessment(
    tmp_path, monkeypatch, retry
):
    monkeypatch.setenv("AGENTX_APP_PASSWORD", "synthetic")
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic")
    root = tmp_path / "archive"
    options = dict(executable=mock_cli(tmp_path, retry), model="gpt-test", max_calls=3)
    initial = report()
    plan = write_plan(tmp_path, initial)
    reader = PackageReader(plan, allow_model=True)
    assert preview(reader)["max_pairs"] == 6
    async with memory_journal() as store:
        info = await execute(reader, store, root, **options)
        calls = 2 + int(retry)
        assert info["attempts"] == calls and info["known_input_tokens"] == calls * 25100
        assert info["known_output_tokens"] == calls * 1300
        assert info["entries"] == 3 and info["assessments"] == 6
        assert info["call_slots"] == list(range(1, calls + 1))
        run = root / "runs/19/1/001"
        batch = load(run / "result.json")["batch"]
        assert batch["attempts"][0]["response_model"] is None
        assert batch["attempts"][0]["outcome"] == ("rejected" if retry else "accepted")
        assert "需求承压" in (run / "report.md").read_text()
        trace = load(run / "trace.json")
        assert trace["diagnostics"]["exported"] == len(trace["spans"]) >= 11
        assert len({span["trace_id"] for span in trace["spans"]}) == 1
        assert [s["name"] for s in trace["spans"] if not s["parent_id"]] == ["study.run"]
        for file in ("log.jsonl", "trace.json", "status.json"):
            assert "合成公司" not in (run / file).read_text()
        assert not any(
            "UNTRUSTED_STDERR" in f.read_text() for f in root.rglob("*") if f.is_file()
        )
        intent = load(root / "calls/001/request.json")
        assert "需求承压" in intent["stdin"] and "142.20" not in intent["stdin"]
        assert "UNSELECTED" not in intent["stdin"]
        assert load(root / "calls/001/response.json")["usage"]["cached_input_tokens"] == 13700
        assert (await execute(reader, store, root, **options))["call_slots"] == []
        offline = PackageReader(plan, allow_model=False)
        assert (await execute(offline, store, root))["entries"] == 3
        second = PackageReader(
            write_plan(tmp_path, report("22", True), initial), allow_model=True
        )
        follow = await execute(second, store, root, **options)
        assert follow["revision"] == 2 and follow["assessments"] == 8
        readback = load(root / "runs/19/2/001/result.json")
        assert len(readback["previous"]) == 2
        assert max(a["version"] for a in readback["batch"]["assessments"]) == 2
        latest = root / f"calls/{2 * calls:03}/request.json"
        data = load(latest)["data"]
        assert len(data["previous"]) == 2 and "11.PRE_CLOSE" not in encode(data)
        assert "未复权" in encode(data)


@pytest.mark.asyncio
async def test_rejection_preserves_unconfirmed_history_without_retry(tmp_path):
    path = write_plan(tmp_path, report())
    reader = PackageReader(path, allow_model=True)
    options = dict(executable=mock_cli(tmp_path, True), model="gpt-test")
    root = tmp_path / "archive"
    async with memory_journal() as store:
        with pytest.raises(ModelError, match="rejected"):
            await execute(reader, store, root, **options)
        assert not (await store.history(reader.scope())).entries
        assert (root / "calls/001/response.json").exists()
        assert not (root / "runs/19/1/001/report.md").exists()
        with pytest.raises(Conflict):
            await execute(reader, store, root, **options)
        assert len(list((root / "calls").iterdir())) == 1


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(schema="incompatible"),
        lambda r: r.update(symbol="600001.SH"),
        lambda r: r.update(company="不同公司"),
        lambda r: r.update(effective_on="2025-12-30"),
        lambda r: r.update(retrospective_only=False),
        lambda r: r.update(disclosed_on="2026-03-26"),
        lambda r: r.update(published_at=NOW),
        lambda r: r["facts"][0].update(period="2026Q1"),
        lambda r: r["facts"][0].update(lineage=[]),
        lambda r: r["facts"][0].update(value="NaN"),
        lambda r: r["facts"][0].update(unit="万元"),
        lambda r: r["passages"][0].update(page=3),
        lambda r: r["passages"][0].update(quality="unusable"),
        lambda r: r["passages"].append(r["passages"][0]),
        lambda r: r["market"].update(basis="unknown"),
        lambda r: r["market"].update(simulated=True),
        lambda r: r["market"].update(disclosed_on="2026-03-26"),
        lambda r: r["market"].update(cutoff="2026-03-26"),
        lambda r: r["market"].update(computed_at=NOW),
        lambda r: r["market"]["metrics"][0].update(start="2026-03-15"),
        lambda r: r["market"]["metrics"][0].update(quality=["unknown_units"]),
        lambda r: r["market"]["metrics"][0]["inputs"][0].update(basis="unadjusted"),
        lambda r: r["market"]["metrics"][0]["inputs"][0].update(day="2026-03-28"),
        lambda r: r["market"]["metrics"][0]["inputs"][0].update(provider="fallback"),
    ],
)
def test_reject_mismatch_in_time_identity_quality_or_location(tmp_path, change):
    data = report()
    change(data)
    with pytest.raises((Rejected, ValidationError)):
        preview(PackageReader(write_plan(tmp_path, data), allow_model=False))


@pytest.mark.parametrize("day", ["2026-03-25", "2026-03-26"])
def test_no_disclosure_day_or_later_as_pre_price(tmp_path, day):
    data = report()
    metric = data["market"]["metrics"][0]
    metric.update(day=day, start=day)
    metric["inputs"][0].update(day=day)
    with pytest.raises(Rejected):
        preview(PackageReader(write_plan(tmp_path, data), allow_model=False))


def test_original_plan_and_package_required_on_each_read(tmp_path):
    path = write_plan(tmp_path, report())
    reader = PackageReader(path, allow_model=True)
    chosen = reader.plan.incoming[0].ref
    private = report()["passages"][1]["ref"]
    assert reader.scope().read(chosen, share=True).page == 2
    with pytest.raises(PermissionError):
        reader.scope().read(private, share=True)
    with pytest.raises(PermissionError):
        PackageReader(path, allow_model=False).scope().read(chosen, share=True)
    with pytest.raises(PermissionError):
        reader.read(
            chosen, research=77, purpose="research", as_of=reader.plan.as_of, share=False
        )
    with pytest.raises(PermissionError):
        reader.read(chosen, research=19, purpose="other", as_of=reader.plan.as_of, share=True)
    path.write_text(encode({}))
    with pytest.raises(Rejected):
        reader.scope().read(chosen)
    write_plan(tmp_path, report())
    (tmp_path / "11.json").write_text(encode({}))
    with pytest.raises(Rejected):
        reader.scope().read(chosen, share=True)
    with pytest.raises(Rejected):
        PackageReader(path, allow_model=True)


def test_preview_prohibits_too_many_pairs_or_arbitrary_research_parameters(tmp_path):
    path = write_plan(tmp_path, report())
    initial = load(path)
    for overrides in (
        dict(run=0),
        dict(as_of="2026-07-16T00:00:00Z"),
        dict(as_of="2026-07-15T09:00:00"),
        dict(proposed_at=NOW),
        dict(cutoff="2026-03-20"),
        dict(command="forbidden"),
        dict(incoming=initial["incoming"] * 3),
        dict(hypotheses=[initial["hypotheses"][0]] * 2),
        dict(incoming=initial["incoming"][1:]),
    ):
        path.write_text(encode({**initial, **overrides}))
        with pytest.raises((Rejected, ValidationError)):
            preview(PackageReader(path, allow_model=True))


@pytest.mark.asyncio
async def test_simultaneous_disclosures_do_not_double_count_market(tmp_path):
    first = report()
    second = report("22")
    # FY and first-quarter reports may be published on the same date.
    first.update(
        market=second["market"], disclosed_on=second["disclosed_on"], cutoff=second["cutoff"]
    )
    path = write_plan(tmp_path, second, first)
    plan = load(path)
    plan.update(recall=[])
    plan["incoming"].append(dict(ref="11.PRE_CLOSE", reason="同日行情"))
    path.write_text(encode(plan))
    reader = PackageReader(path, allow_model=True)
    async with memory_journal() as store:
        info = await execute(
            reader,
            store,
            tmp_path / "private",
            executable=mock_cli(tmp_path),
            model="gpt-test",
        )
    assert (info["entries"], info["duplicates"], info["assessments"]) == (3, 1, 6)


def test_mysql_study_accepts_only_declared_local_database(monkeypatch):
    from agentx.study.__main__ import _settings

    values = {
        "AGENTX_DB_NAME": "agentx_round04",
        "AGENTX_DB_HOST": "127.0.0.1",
        "AGENTX_DB_PORT": "41111",
        "AGENTX_APP_USER": "sample",
        "AGENTX_APP_PASSWORD": "offline",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    assert _settings().port == 41111
    with pytest.raises(PermissionError):
        _settings(reading=True)
    monkeypatch.setenv("AGENTX_DB_NAME", "agentx_round05")
    assert _settings(reading=True).port == 41111
    with pytest.raises(PermissionError):
        _settings()
    monkeypatch.setenv("AGENTX_DB_NAME", values["AGENTX_DB_NAME"])
    for key, value in (
        ("AGENTX_DB_HOST", "remote.invalid"),
        ("AGENTX_DB_NAME", "other"),
        ("AGENTX_APP_USER", "ROOT"),
    ):
        monkeypatch.setenv(key, value)
        with pytest.raises(PermissionError):
            _settings()
        monkeypatch.setenv(key, values[key])


@pytest.mark.asyncio
async def test_date_only_cannot_be_reused_as_strict_visibility_or_outside_window(tmp_path):
    from datetime import date

    from agentx._evidence_example import fake
    from agentx.evidence.materials import FakeReader
    from agentx.evidence.service import EvidenceService
    from agentx.observability import Observability

    reader = PackageReader(write_plan(tmp_path, report()), allow_model=True)
    assert reader.selected()[0].source_at is None
    review = reader.review
    early = review.reconstruction.model_copy(update={"cutoff": date(2026, 3, 24)})
    async with memory_journal() as journal:
        service = EvidenceService(reader, journal, fake(), Observability())
        # The plan now rejects a replacement before the general date-only rule.
        # Exercise that second guard independently on the same synthetic projection.
        unbound = FakeReader(reader.selected(), research=review.research, allow_model=True)
        generic = EvidenceService(unbound, journal, fake(), Observability())
        for window in (None, early):
            changed = review.model_copy(update={"reconstruction": window})
            with pytest.raises(PermissionError, match="review"):
                await service.register(changed)
            with pytest.raises(Rejected, match="reconstruction"):
                await generic.register(changed)


def test_legacy_records_and_limits_keep_their_original_digest_shape():
    from agentx._evidence_example import FIRST, example_reader, first_review
    from agentx.evidence.materials import Scope
    from agentx.llm import Limits

    legacy = Scope(example_reader(), 7, "research", FIRST).read("orders")
    assert "disclosed_on" not in legacy.model_dump(mode="json")
    assert "reconstruction" not in first_review().model_dump(mode="json")
    assert set(Limits().model_dump()) == {
        "max_calls",
        "max_attempts",
        "input_bytes",
        "output_tokens",
        "tokens",
        "timeout_s",
    }


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(retrospective_only=1),
        lambda d: d["market"].update(retrospective_only=1),
        lambda d: d["market"].update(simulated=0),
        lambda d: d["market"].update(fetched_at=None),
        lambda d: d["market"].update(fetched_at="2026-03-23T06:00:00+08:00"),
        lambda d: d["market"].update(fetched_at="2026-03-24T06:00:00+08:00"),
        lambda d: d["facts"][0].update(unit="%"),
        lambda d: d["facts"][0].update(
            locator="11.pdf#page=4&row=0&column=0",
            lineage=["11.pdf#page=4&row=0&column=0"],
        ),
        lambda d: d["facts"][0]["lineage"].append("11.pdf#page=4&row=3&column=2"),
        lambda d: d["market"]["metrics"][0].update(unit="share"),
        lambda d: d["market"]["metrics"][0].update(value="-5"),
        lambda d: d["market"]["metrics"][0].update(value="123.41"),
        lambda d: d["market"]["metrics"][0]["inputs"][0].update(close="123.41"),
        lambda d: d["market"]["metrics"][0]["inputs"][0].update(value="123.41"),
        lambda d: d["market"]["metrics"][0]["inputs"][0].update(json_pointer="/bars/00"),
    ],
)
def test_incoherent_finance_or_price_rejected_even_with_matching_external_digest(
    tmp_path, change
):
    data = report(raw=True)
    change(data)
    with pytest.raises((Rejected, ValidationError)):
        preview(PackageReader(write_plan(tmp_path, data), allow_model=False))


@pytest.mark.parametrize("name", ["PRE_MA5", "PRE_RETURN5", "PRE_AMOUNT", "PRE_UNKNOWN"])
def test_wrong_input_count_or_unknown_metric(tmp_path, name):
    data = report(raw=True)
    metric = data["market"]["metrics"][0]
    metric.update(name=name, unit="ratio" if name == "PRE_RETURN5" else "CNY")
    path = write_plan(tmp_path, data)
    plan = load(path)
    plan["incoming"][-1]["ref"] = f"11.{name}"
    path.write_text(encode(plan))
    with pytest.raises(Rejected, match="unsupported metric"):
        preview(PackageReader(path, allow_model=False))


def test_derived_fact_must_point_to_the_exact_number_of_distinct_cells(tmp_path):
    data = report()
    fact = data["facts"][0]
    fact.update(metric="revenue_yoy", ref=fact["ref"] + "_yoy", unit="%")
    for extra in ([], [fact["locator"]]):
        fact["lineage"] = [fact["locator"], *extra]
        with pytest.raises(Rejected, match="financial fact"):
            preview(PackageReader(write_plan(tmp_path, data), allow_model=False))
    fact["lineage"] = [fact["locator"], "11.pdf#page=4&row=2&column=4"]
    assert (
        PackageReader(write_plan(tmp_path, data), allow_model=False).selected()[1].fact.unit
        == "%"
    )


@pytest.mark.parametrize("fault", ["provider", "field", "position", "hash", None])
def test_window_uses_distinct_close_observations_from_one_provider(tmp_path, fault):
    data = report()
    metric = data["market"]["metrics"][0]
    first = metric["inputs"][0]
    rows = [
        dict(
            first,
            line=i,
            end_line=i,
            day=f"2026-03-{day}",
            row_sha256=sha256(str(i).encode()).hexdigest(),
        )
        for i, day in enumerate((18, 19, 20, 23, 24), 1)
    ]
    metric.update(name="PRE_MA5", inputs=rows, start=rows[0]["day"])
    if fault == "provider":
        rows[-1]["provider"] = "tencent_close_snapshot"
    elif fault == "field":
        rows[0]["value"] = "132"
    elif fault == "position":
        rows[-1].update(line=1, end_line=1)
    elif fault == "hash":
        rows[-1]["row_sha256"] = rows[0]["row_sha256"]
    path = write_plan(tmp_path, data)
    plan = load(path)
    plan["incoming"][-1]["ref"] = "11.PRE_MA5"
    path.write_text(encode(plan))
    reader = PackageReader(path, allow_model=False)
    if fault is None:
        assert len(reader.selected()[-1].fact.lineage) == 5
    else:
        with pytest.raises(Rejected):
            preview(reader)


@pytest.mark.asyncio
async def test_tampering_with_public_view_cannot_change_stored_evidence_or_future_readback(
    tmp_path,
):
    source = report(raw=True)
    plan = write_plan(tmp_path, source)
    reader = PackageReader(plan, allow_model=True)
    before = reader.selected()
    # Frozen report headers have no mutable raw dictionaries. The private index
    # stores immutable canonical row strings, never aliases to the parsed JSON.
    for key in ("passages", "facts", "market"):
        assert not hasattr(reader.reports["11"], key)
    with pytest.raises(TypeError):
        reader.reports["11"] = source
    with pytest.raises(ValidationError):
        reader.reports["11"].company = "其他"
    with pytest.raises(TypeError):
        reader._index[before[0].ref] = source
    detached = before[0].model_dump()
    detached["passage"] = "未在原文的合成内容。"
    source["facts"][0]["value"] = "200000.00"
    assert reader.selected() == before
    async with memory_journal() as db:
        result = await execute(
            reader, db, tmp_path / "private", executable=mock_cli(tmp_path), model="gpt-test"
        )
        assert result["entries"] == 3
        reopened = PackageReader(plan, allow_model=False)
        history = await db.history(reopened.scope())
        assert [history.entries[s.ref].source.pin() for s in before] == [
            s.pin() for s in before
        ]
        assert history.entries[before[1].ref].source.fact.value == "142.20"


def post_window(*, raw=True):
    data = report(raw=raw)
    data["cutoff"] = data["market"]["cutoff"] = "2026-04-02"
    metric = data["market"]["metrics"][0]
    days = ("2026-03-26", "2026-03-27", "2026-03-30", "2026-03-31", "2026-04-01", "2026-04-02")
    rows = []
    for i, day in enumerate(days):
        row = dict(
            metric["inputs"][0],
            day=day,
            close=str(100 + i),
            value=str(100 + i),
            line=i + 1,
            end_line=i + 1,
            row_sha256=sha256(day.encode()).hexdigest(),
        )
        if raw:
            row["json_pointer"] = f"/bars/{i}"
        rows.append(row)
    metric.update(
        name="POST_RETURN5",
        unit="ratio",
        value="0.05000000",
        day=days[-1],
        start=days[0],
        inputs=rows,
        definition="披露日后五日简单收益率",
    )
    return data


def select_market(tmp_path, data):
    path = write_plan(tmp_path, data)
    plan = load(path)
    choice = plan["incoming"].pop()
    for metric in data["market"]["metrics"]:
        plan["incoming"].append(dict(choice, ref=f"11.{metric['name']}"))
    path.write_text(encode(plan))
    return PackageReader(path, allow_model=False)


@pytest.mark.parametrize("fault", ["opposite", "pointer", "overlap", "same_start"])
def test_reject_wrong_return_and_reused_file_positions(tmp_path, fault):
    data = post_window(raw=fault in ("opposite", "pointer"))
    metric = data["market"]["metrics"][0]
    if fault == "opposite":
        metric["value"] = "-0.05000000"
    if fault == "pointer":
        metric["inputs"][-1]["json_pointer"] = "/bars/0"
    if fault == "overlap":
        metric["inputs"][1]["end_line"] = 3
    if fault == "same_start":
        metric["inputs"][-1]["line"] = 1
    reader = select_market(tmp_path, data)
    with pytest.raises(Rejected):
        preview(reader)


@pytest.mark.parametrize("raw", [False, True])
def test_minified_json_and_multiline_csv_in_file_order_independent_of_trade_date(tmp_path, raw):
    data = post_window(raw=raw)
    for i, row in enumerate(data["market"]["metrics"][0]["inputs"]):
        if raw:
            row.update(line=1, end_line=1)
        else:
            row.update(line=20 - i * 2, end_line=21 - i * 2)
    source = select_market(tmp_path, data).selected()[-1]
    assert source.fact.value == "0.05000000" and len(source.fact.lineage) == 6


@pytest.mark.parametrize(
    ("last", "expected", "wrong"),
    [
        ("2.00000001", "0.00000000", "0.00000001"),
        ("2.00000003", "0.00000002", "0.00000001"),
        ("1.99999997", "-0.00000002", "-0.00000001"),
        ("1.90", "-0.05000000", "0.05000000"),
    ],
)
def test_return_uses_half_even_and_ignores_the_callers_rounding(
    tmp_path, last, expected, wrong
):
    from decimal import ROUND_UP, localcontext

    data = post_window()
    metric = data["market"]["metrics"][0]
    metric["inputs"][0].update(value="2", close="2")
    metric["inputs"][-1].update(value=last, close=last)
    with localcontext() as local:
        local.prec = 3
        local.rounding = ROUND_UP
        metric["value"] = expected
        assert select_market(tmp_path, data).selected()[-1].fact.value == expected
        metric["value"] = wrong
        with pytest.raises(Rejected, match="disagrees"):
            preview(select_market(tmp_path, data))


@pytest.mark.parametrize(
    ("metric", "closes", "expected"),
    [
        ("PRE_MA5", [1, 2, 3, 4, 5], "3.00000000"),
        ("PRE_RETURN5", [110, 102, 103, 104, 105, 100], "-0.09090909"),
        ("PRE_DRAWDOWN60", [100, 120] + [90] * 58, "0.25000000"),
        # Equal counts of +1/5 and -1/6. Population sigma is 11/60.
        ("PRE_VOLATILITY20", [100, 120] * 10 + [100], "0.18333333"),
    ],
)
def test_arithmetic_only_on_supplied_values(metric, closes, expected):
    row = report()["market"]["metrics"][0]
    line = row["inputs"][0]
    row.update(
        name=metric,
        unit="CNY" if metric == "PRE_MA5" else "ratio",
        value=expected,
        inputs=[dict(line, close=str(n), value=str(n)) for n in closes],
    )
    materials._check_window_value(materials.Metric.model_validate_json(encode(row)))
    row["value"] = "0.01000000"
    with pytest.raises(Rejected, match="disagrees"):
        materials._check_window_value(materials.Metric.model_validate_json(encode(row)))


@pytest.mark.parametrize("raw", [True, False])
def test_two_distinct_windows_cannot_reuse_the_same_source_position_for_different_days(
    tmp_path, raw
):
    data = post_window(raw=raw)
    data["market"]["metrics"].append(report(raw=raw)["market"]["metrics"][0])
    with pytest.raises(Rejected, match="pointer|overlapping"):
        preview(select_market(tmp_path, data))


@pytest.mark.parametrize("fault", [True, False])
def test_two_ohlc_fields_can_share_a_row_but_must_agree_on_its_close(tmp_path, fault):
    data = report(raw=True)
    opening = report(raw=True)["market"]["metrics"][0]
    opening.update(name="PRE_OPEN", value="111.00")
    opening["inputs"][0].update(value="111.00")
    data["market"]["metrics"].append(opening)
    if fault:
        opening["inputs"][0].update(close="123.42")
        with pytest.raises(Rejected, match="conflicting price"):
            preview(select_market(tmp_path, data))
    else:
        assert preview(select_market(tmp_path, data))["max_pairs"] == 8


@pytest.mark.parametrize("fault", ["high_below_open", "low_above_open", "different_end_day"])
def test_joint_price_windows_must_have_consistent_ranges_and_dates(tmp_path, fault):
    data = report(raw=True)
    opening = report(raw=True)["market"]["metrics"][0]
    other = report(raw=True)["market"]["metrics"][0]
    opening.update(name="PRE_OPEN", value="141")
    other.update(name="PRE_HIGH", value="140")
    if fault == "low_above_open":
        opening.update(value="110")
        other.update(name="PRE_LOW", value="111")
    if fault == "different_end_day":
        opening.update(start="2026-03-23", day="2026-03-23", value="121")
        opening["inputs"][0].update(
            day=opening["day"],
            json_pointer="/bars/1",
            row_sha256="e" * 64,
        )
    for item in (opening, other):
        item["inputs"][0].update(value=item["value"])
    data["market"]["metrics"] = [opening, other]
    with pytest.raises(Rejected, match="range|windows"):
        preview(select_market(tmp_path, data))
