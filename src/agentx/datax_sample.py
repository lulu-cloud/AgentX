"""Read-only application adapter for a single frozen synthetic DataX export. No live API."""

from datetime import date, datetime

from agentx.evidence.materials import Fact, Rejected, Scope, Source, fixed_time, text_digest
from agentx.evidence.records import Event, Review
from agentx.evidence.service import EvidenceService
from agentx.llm import decode, encode, fingerprint

PROVIDER_SHA = "56dfaa61e1d21191129e311a91e4a9bd8c8c8dbf"
OLD = "sample.close.v1"
MA5 = "sample.ma5.v2"
# The four projections don't reconstruct the full manifest. Pin their typed JSON separately.
_PINS = {
    "snapshot": "01694d8df0ffb19c0bc4549acc3eede788ae2dd50b8c9bc21f4abf7e8b90623f",
    "metric_result": "b3579c137b8fb73ca0196d96937a53e246a5990e32d047087aa07e2076bb9722",
    "evidence_reference": "6a234140e11923b0c07f68707184b87b3075e2fcb98d14f20ab89992affd2a83",
    "change_manifest": "8eb8afa8619a00d45ec13a1fbc63c6d64f1d358ae18abbbedb1880adfea991b7",
}


class RealignmentRequired(Rejected):
    """The supplied cursor does not join our last confirmed publication."""


def _time(value):
    at = datetime.fromisoformat(value)
    if at.utcoffset() is None:
        raise Rejected("unknown time offset")
    return at


class FrozenDataX:
    """A fake provider. Access scope and research authorization are separate from file data."""

    def __init__(self, samples: dict[str, str], *, research: int):
        self._samples = dict(samples)
        self.research = research
        self.revoked = False

    def _load(self, name, as_of):
        data = decode(self._samples[name])
        if (
            data["sample_version"] != "synthetic.v1"
            or data["contract_version"] != "research.draft.1"
            or data["dataset_id"] != "demo.daily"
            or type(data["dataset_version"]) is not int
            or data["dataset_version"] != 1
        ):
            raise Rejected("incompatible dataset")
        if _time(data["published_at"]) > as_of or (
            name != "change_manifest"
            and (
                data["mode"] != "strict"
                or not _time(data["published_at"]) <= _time(data["as_of"]) <= as_of
            )
        ):
            raise Rejected("outside strict cutoff")
        return data

    @staticmethod
    def _pin(name: str, data: dict):
        if fingerprint(data) != _PINS[name]:
            raise Rejected("unverified projection")

    def read(self, ref, *, research, purpose, as_of, share):
        if self.revoked or self.research != research or purpose != "research" or share:
            raise PermissionError("not licensed for this use")
        if ref not in (OLD, MA5):
            raise Rejected("unknown alias")
        try:
            return self._read(ref, fixed_time(as_of))
        except Rejected:
            raise
        except (KeyError, IndexError, ValueError, TypeError, RecursionError, OverflowError):
            raise Rejected("invalid export") from None

    def _read(self, ref, as_of):
        old = self._load("evidence_reference", as_of)
        raw = decode(old["raw_utf8"])
        if (
            old["flags"] != []
            or not old["basis"] == raw["basis"] == "unadjusted"
            or raw["price_unit"] != old["price_unit"]
            or old["locator"]["field"] != "close"
            or raw["status"] != "observed"
            or not old["observed_on"] == old["day"] == raw["trade_date"]
            or old["source_time"] != raw["source_time"]
            or not (
                _time(old["source_time"])
                <= _time(old["first_seen_at"])
                <= _time(old["fetched_at"])
                <= _time(old["parsed_at"])
                <= _time(old["available_at"])
                <= _time(old["published_at"])
            )
            or text_digest(old["raw_utf8"]) != old["raw_digest"]
            or str(raw[old["locator"]["field"]]) != old["close"]
            or raw["estimated"] is not False
        ):
            raise Rejected("unverified old row")
        self._pin("evidence_reference", old)
        identity = encode(
            {
                key: old[key]
                for key in (
                    "dataset_id",
                    "dataset_version",
                    "sample_version",
                    "contract_version",
                    "mode",
                )
            }
        )
        common = dict(
            ref=ref,
            document=old["dataset_id"],
            subject=old["entity_id"],
            period=old["day"],
            effective_on=date.fromisoformat(old["day"]),
            page=None,
            paragraph=None,
            passage=None,
            quality="valid",
        )
        if ref == OLD:
            # An earlier study needs no access to the three later files.
            return Source(
                **common,
                origin=old["source"],
                slot="S1.close",
                revision=old["revision"],
                snapshot=old["snapshot"],
                section="close",
                locator=encode(old["locator"]),
                source_at=_time(old["source_time"]),
                fetched_at=_time(old["fetched_at"]),
                available_at=_time(old["available_at"]),
                published_at=_time(old["published_at"]),
                fact=Fact(
                    label="未复权收盘",
                    value=old["close"],
                    unit=old["price_unit"],
                    lineage=(
                        old["delivery_id"],
                        old["origin_batch"],
                        old["raw_digest"],
                        identity,
                        encode(
                            {
                                key: old[key]
                                for key in (
                                    "first_seen_at",
                                    "parsed_at",
                                    "observed_on",
                                    "flags",
                                    "basis",
                                    "sequence",
                                    "as_of",
                                )
                            }
                        ),
                        PROVIDER_SHA,
                    ),
                ),
            )
        snap = self._load("snapshot", as_of)
        metric = self._load("metric_result", as_of)
        manifest = self._load("change_manifest", as_of)
        changes = manifest["changes"]
        inputs = metric["inputs"]
        if (
            type(changes) is not list
            or len(changes) != 1
            or type(changes[0]) is not dict
            or type(inputs) is not list
            or len(inputs) != 5
            or any(type(row) is not dict for row in inputs)
        ):
            raise Rejected("invalid change or metric inputs")
        change = changes[0]
        if not (
            snap["access_scope"] == "synthetic-research"
            and snap["previous"] == manifest["cursor_from"] == old["snapshot"]
            and snap["published_at"] == metric["published_at"] == manifest["published_at"]
            and snap["coverage"]["requested_sessions"] == snap["coverage"]["valid_sessions"]
            and change["kind"] == "correction"
            and change["day"] == old["day"] == metric["day"] == inputs[-1]["day"]
            and change["field"] == metric["definition"]["field"] == "close"
            and metric["definition"]["basis"] == old["basis"]
            and not metric["warmup"]
            and inputs[-1]["source"] == old["source"]
            and inputs[-1]["revision"] > old["revision"]
            and snap["reference"]
            == manifest["cursor_to"]
            == metric["snapshot"]
            == metric["source_reference"]
            and snap["entity"]["entity_id"]
            == metric["entity_id"]
            == change["entity_id"]
            == old["entity_id"]
            and snap["calendar"] == metric["definition"]["calendar"]
            and metric["unit"] == old["price_unit"]
            and not metric["gaps"]
            and len(inputs) == metric["valid_days"]
            and all(
                _time(item["available_at"]) <= _time(metric["computed_at"]) for item in inputs
            )
            and _time(metric["computed_at"])
            <= _time(metric["available_at"])
            <= _time(snap["published_at"])
            and change["before"] == {k: old[k] for k in ("close", "raw_digest", "revision")}
            and change["after"]
            == {k: inputs[-1][k] for k in ("close", "raw_digest", "revision")}
        ):
            raise Rejected("inconsistent lineage")
        self._pin("snapshot", snap)
        self._pin("metric_result", metric)
        self._pin("change_manifest", manifest)
        return Source(
            **common,
            origin="demo.daily",
            slot="S1.MA5",
            revision=1,
            snapshot=snap["reference"],
            section="MA5",
            locator="metric_result.json#/value",
            source_at=None,
            fetched_at=None,
            available_at=_time(metric["available_at"]),
            published_at=_time(snap["published_at"]),
            fact=Fact(
                label="MA5",
                value=metric["value"],
                unit=metric["unit"],
                lineage=(
                    encode(metric["definition"]),
                    metric["computed_at"],
                    *(encode(row) for row in inputs),
                    encode(change["affected_inputs"]),
                    identity,
                    encode(
                        {
                            key: snap[key]
                            for key in (
                                "grain",
                                "access_scope",
                                "entity",
                                "calendar",
                                "coverage",
                                "batch_id",
                                "previous",
                                "as_of",
                            )
                        }
                    ),
                    PROVIDER_SHA,
                ),
                change_id=change["change_id"],
            ),
        )


async def consume_change(
    service: EvidenceService, *, research: int, cursor: str, as_of: datetime, run: int
) -> str:
    """Acknowledge only a batch that recorded both the metric and the review event."""
    scope = Scope(service.reader, research, "research", as_of)
    old, metric = scope.read(OLD), scope.read(MA5)
    history = await service.journal.history(scope)
    if OLD not in history.entries:
        raise RealignmentRequired("load the original snapshot first")
    event = Event(target=OLD, action="review", reason=metric.fact.change_id)
    if MA5 in history.entries:
        if cursor not in (old.snapshot, metric.snapshot):
            raise RealignmentRequired("unknown publication")
        if not any(
            event in batch.receipt.request.events
            and any(entry.source == metric for entry in batch.entries)
            for batch in history.batches
        ):
            raise RealignmentRequired("metric exists without change receipt")
        return metric.snapshot
    if cursor != old.snapshot:
        raise RealignmentRequired("re-open the pinned old snapshot")
    batch = await service.register(
        Review(
            research=research,
            run=run,
            as_of=as_of,
            topic="复核既有的收盘价引用",
            incoming=(MA5,),
            events=(event,),
        )
    )
    if not any(entry.source == metric for entry in batch.entries):
        raise RealignmentRequired("missing metric receipt")
    return metric.snapshot
