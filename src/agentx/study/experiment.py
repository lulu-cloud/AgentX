"""One operator-selected run. The Evidence service owns all decisions and commits."""

import time
from dataclasses import asdict
from pathlib import Path

from agentx._archive import claim, exclusive, preserve, private_dir
from agentx._export import MemoryExporter
from agentx.codex_cli import CodexCLI
from agentx.config import Settings
from agentx.evidence.materials import Rejected
from agentx.evidence.records import Batch, History
from agentx.evidence.service import EvidenceService
from agentx.evidence.store import Journal
from agentx.llm import Limits, ModelError, Provider
from agentx.observability import Observability
from agentx.study.materials import PackageReader
from agentx.study.report import markdown


def limits(max_calls: int) -> Limits:
    if max_calls not in (2, 3):
        raise ModelError("budget")
    return Limits(
        max_calls=max_calls,
        max_attempts=max_calls - 1,
        input_bytes=32_000,
        output_tokens=14_000,
        overhead_tokens=32_000,
        tokens=240_000,
        timeout_s=180,
        allow_unreported_model=True,
    )


def preview(reader: PackageReader) -> dict:
    sources = reader.selected()
    return dict(
        research=reader.plan.research,
        run=reader.plan.run,
        retrospective_only=True,
        cutoff=str(reader.plan.cutoff),
        selection_digest=reader.review.reconstruction.selection_digest,
        max_pairs=2 * len(sources),
        **(
            {
                "reading_limits": {
                    "additional_grants": len(reader.plan.reading.grants),
                    "selected_only_at_run": True,
                    "history_limit": reader.plan.reading.history_limit,
                    "byte_limit": reader.plan.reading.byte_limit,
                }
            }
            if reader.plan.reading
            else {}
        ),
        selection=[
            dict(
                ref=s.ref,
                kind="passage" if s.passage else "fact",
                quality=s.quality,
                excerpt_bytes=len(s.excerpt.encode()),
                recalled=s.ref in reader.review.recall,
            )
            for s in sources
        ],
    )


def _summary(batch: Batch) -> dict:
    known = [attempt for attempt in batch.attempts if attempt.input_tokens is not None]
    return dict(
        research=batch.receipt.request.research,
        run=batch.receipt.request.run,
        revision=batch.receipt.revision,
        entries=len(batch.entries),
        assessments=len(batch.assessments),
        gaps=len(batch.receipt.gaps),
        duplicates=len(batch.receipt.duplicates),
        attempts=len(batch.attempts),
        metered_attempts=len(known),
        known_input_tokens=sum(a.input_tokens for a in known) if known else None,
        known_output_tokens=sum(a.output_tokens for a in known) if known else None,
        model_elapsed_ms=round(sum(a.elapsed_ms for a in batch.attempts), 3),
    )


def _trace(exporter: MemoryExporter, obs: Observability) -> dict:
    return {
        "diagnostics": asdict(obs.stats),
        "evicted": exporter.evicted,
        "spans": [
            dict(
                name=s.name,
                trace_id=f"{s.context.trace_id:032x}",
                span_id=f"{s.context.span_id:016x}",
                parent_id=f"{s.parent.span_id:016x}" if s.parent else None,
                status=s.status.status_code.name,
                start_ns=s.start_time,
                end_ns=s.end_time,
                attributes=dict(s.attributes),
                events=[dict(name=e.name, attributes=dict(e.attributes)) for e in s.events],
            )
            for s in exporter.spans
        ],
    }


async def _record(
    reader: PackageReader,
    journal: Journal,
    obs: Observability,
    provider: Provider | None,
    max_calls: int,
) -> tuple[Batch, History]:
    review, scope = reader.review, reader.scope()
    reader.selected()
    with obs.span("evidence.read", research_id=review.research, run_id=review.run):
        history = await journal.history(scope)
    if provider is not None:
        for previous in history.batches:
            old = previous.receipt.request
            if (
                not old.reconstruction
                or old.reconstruction.cutoff > review.reconstruction.cutoff
                or old.hypotheses != review.hypotheses
                or old.reconstruction.proposed_at != review.reconstruction.proposed_at
                or old.reconstruction.hypotheses_source
                != review.reconstruction.hypotheses_source
            ):
                raise Rejected("different hypothesis baseline or later history")
        service = EvidenceService(reader, journal, provider, obs, limits(max_calls))
        saved = await service.register(review)
        # Rehydrate from a fresh read transaction before publishing any result.
        with obs.span("evidence.read", research_id=review.research, run_id=review.run):
            history = await journal.history(scope)
        if saved != history.at(review.run):
            raise Rejected("readback mismatch")
    batch = history.at(review.run)
    if batch is None or batch.receipt.request != review:
        raise Rejected("unconfirmed study")
    return batch, history


def _export(reader: PackageReader, batch: Batch, history: History, path: Path, info: dict):
    refs = batch.receipt.assessed
    evidence = [history.entries[ref] for ref in refs]
    previous = [
        a
        for b in history.batches
        if b.receipt.revision < batch.receipt.revision
        for a in b.assessments
        if a.judgment.evidence in batch.receipt.request.recall
    ]
    scope = reader.scope()
    items = {pin.ref: scope.verify(pin) for pin in batch.receipt.pins}
    primary = set(reader.review.incoming + reader.review.recall)
    actual = dict.fromkeys(
        ref for attempt in batch.attempts for ref in attempt.context if ref not in primary
    )
    auxiliary = [items[ref] for ref in actual]
    preserve(
        path / "result.json",
        {
            **info,
            "batch": batch.model_dump(mode="json"),
            "assessed_evidence": [e.model_dump(mode="json") for e in evidence],
            "previous": [a.model_dump(mode="json") for a in previous],
            **(
                {"auxiliary": [s.model_dump(mode="json") for s in auxiliary]}
                if batch.receipt.reading
                else {}
            ),
        },
    )
    with exclusive(path / "report.md") as stream:
        stream.write(markdown(reader, batch, evidence, previous, info, auxiliary))


async def execute(
    reader: PackageReader,
    journal: Journal,
    root: Path,
    *,
    executable: Path | None = None,
    model: str | None = None,
    max_calls: int = 2,
) -> dict:
    review = reader.review
    started = time.monotonic_ns()
    directory = private_dir(private_dir(private_dir(root) / "runs") / str(review.research))
    path = claim(private_dir(directory / str(review.run)), 999)
    info = dict(
        research=review.research,
        run=review.run,
        invocation=int(path.name),
        mode="run" if executable else "show",
    )
    provider = None
    exporter = MemoryExporter(128)
    with exclusive(path / "log.jsonl") as stream:
        obs = Observability(Settings(), stream=stream, exporter=exporter)
        try:
            preserve(path / "plan.json", reader.plan.model_dump(mode="json"))
            if executable:
                if not reader.allow_model or model is None:
                    raise PermissionError("model disabled")
                provider = CodexCLI(
                    executable,
                    model,
                    root,
                    research=review.research,
                    run=review.run,
                    invocation=int(path.name),
                )
                preserve(
                    path / "limits.json",
                    {
                        **limits(max_calls).model_dump(),
                        "root_slot_limit": provider.slot_limit,
                    },
                )
            async with obs:
                with obs.span("study.run", research_id=review.research, run_id=review.run):
                    batch, history = await _record(reader, journal, obs, provider, max_calls)
                    info.update(_summary(batch))
                    info.update(call_slots=provider.slots if provider else [])
                    with obs.span("study.archive"):
                        _export(reader, batch, history, path, info)
            info.update(outcome="verified")
        except ModelError as exc:
            info.update(outcome=exc.args[0])
            raise
        finally:
            info.update(
                elapsed_ms=round((time.monotonic_ns() - started) / 1e6, 3),
                call_slots=provider.slots if provider else [],
            )
            info.setdefault("outcome", "unconfirmed")
            preserve(path / "status.json", info)
            preserve(path / "trace.json", _trace(exporter, obs))
    return info
