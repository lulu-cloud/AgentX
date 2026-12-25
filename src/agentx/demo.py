"""A fixed synthetic call sequence. No database, network, model or task scheduler."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections import defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING

from agentx.observability import MemoryExporter, Observability

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import ReadableSpan


class DemoExporter(MemoryExporter):
    """Fail only the independent probe, so the main tree can still be inspected."""

    async def export(self, spans: Sequence[ReadableSpan]) -> bool:
        if spans[0].name == "export_probe":
            raise OSError("synthetic exporter failure")
        return await super().export(spans)


async def fake_tool(value: int, *, fail: bool = False) -> int:
    await asyncio.sleep(0)
    if fail:
        raise RuntimeError("synthetic tool failure")
    return value


async def _query(obs: Observability, left: int, right: int) -> tuple[int, int]:
    barrier = asyncio.Barrier(2)

    async def branch(task_id: int, value: int) -> int:
        first = task_id * 10 + 1
        try:
            with obs.span("fake_tool", task_id=task_id, attempt_id=first, call_id=first + 1000):
                await barrier.wait()  # both branches must be inside their own scopes
                return await fake_tool(value, fail=task_id == 11)
        except RuntimeError:
            with obs.span(
                "fake_tool",
                task_id=task_id,
                attempt_id=first + 1,
                call_id=first + 1001,
                retry_of=first,
            ):
                return await fake_tool(value)

    async with asyncio.TaskGroup() as group:
        a = group.create_task(branch(11, left))
        b = group.create_task(branch(12, right))
    return a.result(), b.result()


async def _optional_probes(obs: Observability, timeout_ms: int) -> None:
    # Handle the two expected failures *outside* their spans.
    try:
        with obs.span("fake_tool", task_id=13, attempt_id=131, call_id=1131):
            async with asyncio.timeout(timeout_ms / 1000):
                await asyncio.Event().wait()
    except TimeoutError:
        pass

    started = asyncio.Event()

    async def blocked():
        with obs.span("fake_tool", task_id=14, attempt_id=141, call_id=1141):
            started.set()
            await asyncio.Event().wait()

    async with asyncio.TaskGroup() as group:
        task = group.create_task(blocked())
        await started.wait()
        task.cancel()


async def simulate(obs: Observability, left: int, right: int, timeout_ms: int) -> int:
    """Two synthetic numbers go through the five named steps exactly once."""
    with obs.span("research.run", research_id=7, run_id=21):
        with obs.span("load_context", task_id=1):
            inputs = (left, right)
        with obs.span("query_data", task_id=2):
            values = await _query(obs, *inputs)
            await _optional_probes(obs, timeout_ms)
        with obs.span("calculate_metric", task_id=3):
            total = sum(values)
        with obs.span("fake_model_call", task_id=4, attempt_id=41, call_id=1041) as usage:
            answer = await fake_tool(total)
            usage.input_tokens, usage.output_tokens = 8, 2
        with obs.span("validate_result", task_id=5):
            if answer != left + right:
                raise ValueError("synthetic result mismatch")
            return answer


def print_tree(spans: Sequence[ReadableSpan]) -> None:
    """Build edges from SDK identities, not export order or the expected call sequence."""
    children = defaultdict(list)
    seen_ids = {(s.context.trace_id, s.context.span_id) for s in spans}
    for span in sorted(spans, key=lambda s: s.start_time):
        key = (span.context.trace_id, span.parent.span_id) if span.parent else None
        children[key if key in seen_ids else None].append(span)

    def walk(key, prefix: str):
        for i, span in enumerate(children[key]):
            last = i == len(children[key]) - 1
            if key is None:
                print(f"Trace {span.context.trace_id:032x}")
            attrs = span.attributes
            parent = f"{span.parent.span_id:016x}" if span.parent else "-"
            detail = " ".join(
                f"{name}={attrs[name]}"
                for name in ("task_id", "attempt_id", "call_id", "retry_of", "error_type")
                if name in attrs
            )
            branch = "└─ " if last else "├─ "
            print(
                f"{prefix}{branch}{span.name} {attrs['result']} {attrs['duration_ms']:.3f}ms "
                f"span={span.context.span_id:016x} parent={parent} {detail}".rstrip()
            )
            walk(
                (span.context.trace_id, span.context.span_id),
                prefix + ("   " if last else "│  "),
            )

    walk(None, "")


async def run_demo(left: int, right: int, timeout_ms: int, healthy_export: bool):
    exporter = MemoryExporter() if healthy_export else DemoExporter()
    async with Observability(exporter=exporter, stream=sys.stdout) as obs:
        result = await simulate(obs, left, right, timeout_ms)
        with obs.span("export_probe"):
            probe = "ok"
    print_tree(exporter.spans)
    print(f"合成校验通过，{left} + {right} = {result}。独立探针业务结果 {probe}。")
    print(f"本地导出 {obs.stats}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=int, default=8)
    parser.add_argument("--right", type=int, default=12)
    parser.add_argument("--timeout-ms", type=int, default=5)
    parser.add_argument("--healthy-export", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.timeout_ms <= 1000:
        parser.error("Use 1–1000 milliseconds")
    asyncio.run(run_demo(args.left, args.right, args.timeout_ms, args.healthy_export))


if __name__ == "__main__":
    main()
