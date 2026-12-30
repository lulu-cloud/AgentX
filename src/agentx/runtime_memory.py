"""Application wiring for a single task. A recall is never a usage receipt."""

from dataclasses import dataclass, field
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from agentx.llm import fingerprint
from agentx.memory import Hit, Memory, Query
from agentx.runtime.contracts import Item, Tool


class Search(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    question: Annotated[str, Field(min_length=1, max_length=512, pattern=r"\S")]


def _item(hit: Hit) -> Item:
    # Do not send private source payloads, reviewer identities, free-form audit notes or
    # the outcome of a different investigation as a fact about this subject.
    c = hit.content
    if not c or hit.historical or hit.slot.kind != "experience":
        raise PermissionError("current experience required")
    label = "模拟审核" if hit.simulation else "已审核"
    summary = (
        f"{label}方法候选，不能证明本任务事实。{hit.slot.topic}。{c.text}"
        f" 适用条件 {c.applies} 限制 {c.limits}"
    )
    if c.counterexamples:
        summary += f" 反例 {c.counterexamples}"
    return Item(
        "memory." + hit.slot.digest[:20] + f".v{hit.version}",
        summary,
        version=fingerprint(hit.model_dump(mode="json", exclude={"why"})),
    )


@dataclass(frozen=True)
class Experiences:
    """Bind the user's partition once in Memory. Only the question is model-selected."""

    memory: Memory
    scene: str
    subject: str
    _topics: dict[str, str] = field(default_factory=dict, init=False, repr=False, compare=False)

    async def recall(self, question: str) -> tuple[Item, ...]:
        result = await self.memory.recall(
            Query(
                scene=self.scene,
                subject=self.subject,
                question=question,
                kinds=("experience",),
                limit=2,
                max_bytes=8200,
            ),
            share=True,
        )
        items = tuple(map(_item, result.hits))
        for item, hit in zip(items, result.hits, strict=True):
            self._topics[item.ref] = hit.slot.topic
        return items

    async def _active(self, args: Search):
        return await self.recall(args.question)

    def tool(self) -> Tool:
        return Tool(
            "search_memory",
            "按新问题查找可借鉴的方法、适用条件与反例。经验可以不用，不能作为本次事实。",
            Search,
            self._active,
            requires_verify=True,
        )

    async def verify(self, items: tuple[Item, ...]) -> bool:
        """Re-read only the requested experience, including the same revision and grant."""
        if not items:
            return True
        # A projection is deliberately independent of rank, score and query wording.
        # Only the current version of the exact slot may be returned to a model.
        if any(item.ref not in self._topics for item in items):
            return False
        topics = tuple(dict.fromkeys(self._topics[item.ref] for item in items))
        return await self.verify_pinned(items, topics=topics)

    async def verify_pinned(self, items: tuple[Item, ...], *, topics: tuple[str, ...]) -> bool:
        """A fresh host can bind a fixed allowlist without reconstructing a rank cache.

        Never derive the allowed topics from stored summaries or the model's request.
        Exact authorized projections must match; omissions and supersessions fail closed.
        """
        if not items:
            return True
        if not topics:
            return False
        result = await self.memory.recall(
            Query(
                scene=self.scene,
                subject=self.subject,
                topics=topics,
                kinds=("experience",),
                limit=100,
                max_bytes=128000,
            ),
            share=True,
        )
        return set(items) <= {_item(hit) for hit in result.hits}


@dataclass(frozen=True)
class Preferences:
    """Explicitly shared current preferences, never inferred from a conversation.

    The trusted host binds Memory to the authenticated principal and chooses
    the allowed topics. No personal preference is required for a session.
    """

    memory: Memory
    scene: str
    topics: tuple[str, ...]
    subject: str | None

    async def recall(self, _goal: str) -> tuple[Item, ...]:
        if not self.topics:
            return ()
        result = await self.memory.recall(
            Query(
                scene=self.scene, subject=self.subject, topics=self.topics, kinds=("identity",)
            ),
            share=True,
        )
        items = []
        for hit in result.hits:
            if (
                hit.slot.kind != "identity"
                or hit.slot.topic not in self.topics
                or hit.historical
                or not hit.content
            ):
                raise PermissionError("current preference required")
            label = "模拟确认" if hit.simulation else "用户已确认"
            items.append(
                Item(
                    "preference." + hit.slot.digest[:20] + f".v{hit.version}",
                    f"{label}偏好，仅作参考，不能证明事实。{hit.slot.topic}。{hit.content.text}",
                    version=fingerprint(hit.model_dump(mode="json", exclude={"why"})),
                )
            )
        return tuple(items)

    async def verify(self, items: tuple[Item, ...]) -> bool:
        return not items or set(items) <= set(await self.recall(""))
