"""Run the study machinery on fully synthetic inputs. No external service or real CLI."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from test_study import mock_cli, report, write_plan

from agentx.evidence.store import memory_journal
from agentx.study.experiment import execute
from agentx.study.materials import PackageReader


async def demo(directory: Path) -> None:
    root = directory / "local"
    path = write_plan(directory, report())
    reader = PackageReader(path, allow_model=True)
    print("合成公司，临时 SQLite 与脚本子进程。所有数值及判断均为虚构。")
    for item in reader.selected():
        print("选择", item.ref, item.excerpt)
    async with memory_journal() as journal:
        result = await execute(
            reader, journal, root, executable=mock_cli(directory), model="gpt-test"
        )
        print("登记证据", result["entries"], "逐项评估", result["assessments"])
        offline = PackageReader(path, allow_model=False)
        shown = await execute(offline, journal, root)
        print("回读批次", shown["revision"], "新增调用", len(shown["call_slots"]))
        source = await journal.expand(offline.scope(), offline.review.incoming[0])
        print("引用", source.locator, source.excerpt)
        saved = (await journal.history(offline.scope())).at(offline.review.run)
        for assessment in saved.assessments:
            judgment = assessment.judgment
            if judgment.evidence == source.ref:
                print("同一段落", judgment.hypothesis, judgment.direction)


if __name__ == "__main__":
    with TemporaryDirectory() as temporary:
        asyncio.run(demo(Path(temporary)))
