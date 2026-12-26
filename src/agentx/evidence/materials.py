"""Read-only, versioned passages or structured observations supplied by an adapter."""

from datetime import UTC, date, datetime, timedelta, timezone
from hashlib import sha256
from typing import Annotated, Literal, Protocol, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from agentx.llm import fingerprint

type Key = Annotated[str, Field(pattern=r"^[a-zA-Z0-9._:-]{1,80}$")]
type Label = Annotated[str, Field(pattern=r"\S", max_length=160)]
type Reference = Annotated[str, Field(pattern=r"\S", max_length=4096)]
type Positive = Annotated[int, Field(ge=1, lt=1 << 63)]


class Frozen(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        revalidate_instances="always",
        frozen=True,
        hide_input_in_errors=True,
    )


class Rejected(ValueError):
    """A controlled reason only. No original text in error messages."""


def fixed_time(value: datetime) -> datetime:
    """Retain the local date and offset. Same-ZoneInfo comparisons otherwise ignore fold."""
    if type(value) is not datetime or (offset := value.utcoffset()) is None:
        raise Rejected("missing time offset")
    if offset % timedelta(minutes=1):
        raise Rejected("offset cannot round-trip")
    try:
        local = value.astimezone(UTC).astimezone(value.tzinfo)
    except OverflowError:
        raise Rejected("time out of range") from None
    if local.replace(tzinfo=None) != value.replace(tzinfo=None):
        raise Rejected("nonexistent local time")
    return value.replace(tzinfo=timezone(offset), fold=0)


type Moment = Annotated[AwareDatetime, AfterValidator(fixed_time)]


class FieldLocation(Frozen):
    """Optional adapter projection. No requirement to invent a PDF position."""

    provider: Key
    dataset: Key
    metric: Key
    definition_version: Key
    consolidation: Label
    period_basis: Label
    raw_unit: Label
    # Pointer into the frozen response. Source.snapshot identifies its bytes.
    pointer: Annotated[str, Field(pattern=r"^/[^\s]+$", max_length=160)]


class Fact(Frozen):
    label: Label
    value: Annotated[str, Field(pattern=r"^-?[0-9]{1,24}(\.[0-9]{1,12})?$")]
    unit: Label
    lineage: Annotated[tuple[Reference, ...], Field(min_length=1, max_length=64)]
    change_id: Label | None = None


class Source(Frozen):
    ref: Key  # immutable passage/version, local to the provider
    origin: Key | None  # confirmed upstream event group, absent if unknown
    slot: Key  # stable position at that origin, including for reprints
    revision: Positive
    document: Key
    snapshot: Key
    section: Label
    paragraph: Positive | None
    page: Positive | None
    locator: Label
    subject: Label
    period: Label
    effective_on: date
    source_at: Moment | None
    # Date-only public disclosure. Never forge a clock time or a collection timestamp.
    # Omit absent additions so pre-existing pins and batch digests stay valid.
    disclosed_on: date | None = Field(default=None, exclude_if=lambda value: value is None)
    fetched_at: Moment | None
    available_at: Moment
    published_at: Moment
    quality: Literal["valid", "insufficient", "unusable"]
    passage: Annotated[str, Field(min_length=1, max_length=1200)] | None
    fact: Fact | None
    field: FieldLocation | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if (self.passage is None) == (self.fact is None):
            raise Rejected("expected one passage or fact")
        timeline = [self.source_at, self.fetched_at, self.available_at, self.published_at]
        known = [moment for moment in timeline if moment is not None]
        if sorted(known) != known:
            raise Rejected("invalid chronology")
        if self.disclosed_on is not None and (
            self.source_at is not None or self.disclosed_on > self.available_at.date()
        ):
            raise Rejected("invalid date-only disclosure")
        if self.passage is not None and (
            not self.passage.strip()
            or not self.page
            or not self.paragraph
            or (None in timeline and self.disclosed_on is None)
        ):
            raise Rejected("missing passage, location or source time")
        if self.fact is not None and self.effective_on > self.available_at.date():
            raise Rejected("future observation")
        if self.field and (
            not self.fact
            or self.page is not None
            or self.paragraph is not None
            or self.locator != self.field.pointer
            or self.fetched_at is None
            or len(self.snapshot) != 64
            or not set(self.snapshot) <= set("0123456789abcdef")
        ):
            raise Rejected("invalid field provenance")
        return self

    @property
    def excerpt(self) -> str:
        if self.fact:
            return f"{self.fact.label} {self.fact.value} {self.fact.unit}"
        return self.passage

    @property
    def group(self) -> str:
        """Only a provider-confirmed common origin/slot/version can collapse observations."""
        if self.origin is None:
            return fingerprint(["unknown", self.ref])
        return fingerprint([self.origin, self.slot, self.revision])

    @property
    def meaning(self) -> str:
        return fingerprint(
            [
                self.subject,
                self.period,
                self.effective_on.isoformat(),
                self.excerpt,
                self.fact.model_dump() if self.fact else None,
                self.quality,
                *([self.field.model_dump()] if self.field else []),
            ]
        )

    def pin(self) -> "Pin":
        return Pin(ref=self.ref, digest=fingerprint(self.model_dump(mode="json")))


class Pin(Frozen):
    ref: Key
    digest: Key


class Reader(Protocol):
    def read(
        self, ref: str, *, research: int, purpose: str, as_of: datetime, share: bool
    ) -> Source: ...


class FakeReader:
    """Immutable inputs and mutable permissions for isolated tests. No remote fallback."""

    def __init__(self, sources: tuple[Source, ...], *, research: int, allow_model: bool):
        self._sources = {source.ref: source for source in sources}
        if len(self._sources) != len(sources):
            raise Rejected("ambiguous source")
        self.research = research
        self.allow_model = allow_model
        self.revoked: set[str] = set()

    def read(
        self, ref: str, *, research: int, purpose: str, as_of: datetime, share: bool
    ) -> Source:
        if (
            self.research != research
            or purpose != "research"
            or ref in self.revoked
            or (share and not self.allow_model)
        ):
            raise PermissionError("access denied")
        item = self._sources.get(ref)
        if item is None or fixed_time(item.published_at) > fixed_time(as_of):
            raise Rejected("not visible")
        return item


class Scope:
    """Re-open at every use, including before retries and after model calls."""

    def __init__(self, reader: Reader, research: int, purpose: str, as_of: datetime):
        if type(research) is not int or research <= 0 or purpose != "research":
            raise PermissionError("invalid scope")
        self.reader, self.research, self.purpose = reader, research, purpose
        self.as_of = fixed_time(as_of)

    def read(self, ref: str, *, share: bool = False) -> Source:
        source = self.reader.read(
            ref, research=self.research, purpose=self.purpose, as_of=self.as_of, share=share
        )
        if type(source) is not Source or source.ref != ref:
            raise Rejected("wrong source")
        source = Source.model_validate(source)
        if source.published_at > self.as_of or source.quality == "unusable":
            raise Rejected("quality or time")
        return source

    def verify(self, pin: Pin, *, share: bool = False) -> Source:
        source = self.read(pin.ref, share=share)
        if source.pin() != pin:
            raise Rejected("source changed")
        return source


def text_digest(text: str) -> str:
    return sha256(text.encode()).hexdigest()
