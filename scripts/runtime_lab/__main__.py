"""Synthetic process-death experiments. Requires an already isolated test fixture."""

import argparse
import asyncio
import io
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

from lab_cases import CASES, EXTRAS
from lab_process import Experiment
from lab_service import Journal, endpoint
from lab_worker import db, worker

from agentx.config import Settings
from agentx.llm import decode
from agentx.observability import Observability
from agentx.persistence import open_database


async def run(args, records):
    cases = sorted(CASES) if args.all else [args.case]
    async with (
        open_database(db()) as sessions,
        Observability(Settings(), stream=io.StringIO()) as obs,
    ):
        for case in cases:
            variants = () if args.interactive else EXTRAS.get(case, ())
            for variant in ("main", *variants):
                service = Journal()
                with endpoint(service) as port:
                    x = Experiment(
                        sessions, obs, service, port, case, variant, args.interactive
                    )
                    print(f"\n{case} ({variant})  Run {x.run_id}", flush=True)
                    records.append(x.data)
                    x.data["verified"] = False
                    await CASES[case](x)
                    x.data["verified"] = True


def main():
    if not __debug__:
        raise RuntimeError("checks must be enabled")
    os.umask(0o077)
    if sys.argv[1:] == ["--worker"]:
        return asyncio.run(worker(decode(sys.stdin.readline())))
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--case", choices=sorted(CASES))
    mode.add_argument("--all", action="store_true")
    parser.add_argument("--output", type=Path, help="new JSON archive, never overwritten")
    parser.add_argument("--interactive", action="store_true", help="step through F03/F06/F07")
    args = parser.parse_args()
    if args.interactive and args.case not in {"F03", "F06", "F07"}:
        parser.error("interactive mode requires --case F03, F06 or F07")
    if not all(os.environ.get(k) for k in ("AGENTX_TEST_PORT", "AGENTX_TEST_APP_KEY")):
        parser.error("run with isolated test fixture")
    report = dict(schema="agentx.lab/1", simulated=True, experiments=[])
    with args.output.open("x", encoding="utf-8") if args.output else nullcontext() as file:
        try:
            asyncio.run(run(args, report["experiments"]))
        finally:
            if file:
                json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
                file.write("\n")


if __name__ == "__main__":
    main()
