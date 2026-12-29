"""Stateless local scoring. Each batch contains only eligible non-identity memories."""

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class Document:
    topic: str
    subject: str | None
    text: str
    applies: str
    pin: str = ""  # Event digest, including the scope and version. Never log it.


type Scores = tuple[float | None, ...]


class Ranker(Protocol):
    """Trusted local computation only. Return one score or abstention per input, in order."""

    name: str

    def score(self, question: str, documents: tuple[Document, ...]) -> Scores: ...


def _terms(text: str) -> set[str]:
    terms = set(re.findall(r"[a-z0-9]{2,}", text.casefold()))
    for word in re.findall(r"[一-鿿]+", text):
        terms.update(word[i : i + 2] for i in range(len(word) - 1))
    return terms


class Baseline:
    """Original character bigrams, alphanumeric words and unweighted set intersection."""

    name = "baseline-v1"

    def explain(self, question: str, documents: tuple[Document, ...]):
        wanted = _terms(question)
        return tuple(
            dict.fromkeys(sorted(wanted & _terms(d.topic + " " + d.text + d.applies)), 1.0)
            for d in documents
        )

    def score(self, question: str, documents: tuple[Document, ...]) -> Scores:
        return tuple(
            float(len(row)) if row else None for row in self.explain(question, documents)
        )


# Separate fields before extracting terms. Never join a sentence ending to a field heading.
_WORDS = re.compile(r"[a-z0-9]{2,}|[㐀-䶿一-鿿]+")
_FILLERS = re.compile(
    "请问|请帮|是否|能否|如何|怎么|怎样|什么|哪些|哪个|为何|为什么|可以|需要|应该|我们|"
    "你们|这个|这些|那个|那些|一个|以及|或者|如果|那么|还有|关于|根据|据此|进行"
)
_STOP = frozenset(
    "the a an of on by in to as at if or and with for from that this these those "
    "it is are was were be have has had do does did my we you your our can could "
    "may would should will how what when where why which please".split()
)


def _tokens(text: str):
    for word in _WORDS.findall(unicodedata.normalize("NFKC", text).casefold()):
        if word.isascii():
            if word not in _STOP:
                yield word
            continue
        for part in _FILLERS.split(word):
            for width in (2, 3):
                for start in range(len(part) - width + 1):
                    yield part[start : start + width]


def _bag(doc: Document) -> Counter[str]:
    title = tuple(_tokens(doc.topic))
    counts = Counter(title * 2)  # Title weight 2. Other fields have weight 1.
    counts.update(_tokens(doc.subject or ""))
    counts.update(_tokens(doc.text))
    counts.update(_tokens(doc.applies))
    return counts


@dataclass(frozen=True, slots=True)
class BM25:
    """BM25 over this batch. Scale by the rarest possible IDF so small batches are usable."""

    min_score: float = 0.0
    name = "bm25-v1"

    def __post_init__(self):
        if (
            type(self.min_score) not in (int, float)
            or not math.isfinite(self.min_score)
            or self.min_score < 0
        ):
            raise ValueError("invalid BM25 floor")

    def explain(self, question: str, documents: tuple[Document, ...]):
        """Pre-threshold term contributions. Only for authorized local inspection."""
        if not documents:
            return ()
        terms = sorted(set(_tokens(question)))
        bags = [_bag(doc) for doc in documents]
        n = len(bags)
        lengths = [bag.total() for bag in bags]
        average = sum(lengths) / n or 1.0
        frequencies = Counter(t for bag in bags for t in bag)
        maximum = math.log((n + 1) / 1.5)
        weights = {
            t: math.log((n + 1) / (frequencies[t] + 0.5)) / maximum
            for t in terms
            if t in frequencies
        }
        result = []
        for bag, length in zip(bags, lengths, strict=True):
            saturation = 1.2 * (0.25 + 0.75 * length / average)
            result.append(
                {
                    t: idf * 2.2 * bag[t] / (bag[t] + saturation)
                    for t, idf in weights.items()
                    if t in bag
                }
            )
        return tuple(result)

    def score(self, question: str, documents: tuple[Document, ...]) -> Scores:
        totals = (sum(row.values()) for row in self.explain(question, documents))
        return tuple(x if x > 0 and x >= self.min_score else None for x in totals)


# The standalone BM25 constructor still exposes unthresholded scores for comparison.
DEFAULT_RANKER = BM25(min_score=0.6)


def evaluate(
    ranker: Ranker, question: str, documents: tuple[Document, ...]
) -> tuple[str, Scores, str | None]:
    """Validate the entire batch. An adapter can never create a candidate or rewrite a hit."""
    if not documents or not question:
        return "rules-v1", (None,) * len(documents), None
    # At most one attempt per built-in. Labels from adapters do not choose the fallback.
    chain = [ranker]
    if type(ranker) not in (BM25, Baseline):
        chain.append(DEFAULT_RANKER)
    if type(ranker) is not Baseline:
        chain.append(Baseline())
    reason = None
    for scorer in chain:
        try:
            name = scorer.name
            if type(name) is not str or name not in (
                "baseline-v1",
                "bm25-v1",
                "embedding-v1",
                "hybrid-v1",
            ):
                reason = "unknown_ranker"
                continue
            values = scorer.score(question, documents)
            if (
                type(values) is tuple
                and len(values) == len(documents)
                and all(x is None or (type(x) is float and math.isfinite(x)) for x in values)
            ):
                return name, values, reason
            reason = "invalid_scores"
        except PermissionError:
            raise PermissionError("memory scoring denied") from None
        except (FileNotFoundError, ImportError):
            reason = "missing_dependency"
        except Exception:
            # Only scoring is inside this block. Use the last failure for diagnostics.
            reason = "scoring_error"
    raise RuntimeError("no local memory scorer available")
