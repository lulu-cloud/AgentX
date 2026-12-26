"""Local synthetic example with the same service and fake model as the regression tests."""

import asyncio

from test_evidence import history, reader, study
from test_reading import Script, fragment, local

from agentx.evidence.records import ReadingPolicy
from agentx.llm import FakeModel


async def main():
    material = reader(
        fragment("before", 2, "供应商提高报价。"),
        fragment("main", 3, "因此我们适当提前采购。"),
        fragment("after", 4, "但需求仍不稳定。"),
        fragment("note", 7, "附注记载库存有所增长。"),
    )
    script = Script()
    script.query = "库存"
    policy = ReadingPolicy(passages=("before", "after", "note"))
    async with study(material, FakeModel(script)) as service:
        saved = await service.register(local("main", policy=policy))
        for attempt in saved.attempts:
            print(attempt.prompt, *attempt.context)
        restored = (await history(service)).at(1)
        assert restored == saved
        print("原句", restored.entries[0].source.excerpt)
        print("联读", *restored.assessments[0].basis)
        print("证据", len(restored.entries), "评估", len(restored.assessments))


if __name__ == "__main__":
    asyncio.run(main())
