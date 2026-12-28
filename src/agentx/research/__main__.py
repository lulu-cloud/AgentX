"""A local, operator-selected sequence of frozen study plans. No discovery or scheduling."""

import argparse
import asyncio
import sys
from io import StringIO
from pathlib import Path

from agentx._archive import claim, exclusive, preserve, private_dir
from agentx.codex_cli import CodexCLI
from agentx.evidence.materials import Rejected
from agentx.evidence.store import Conflict
from agentx.llm import ModelError, encode, fingerprint
from agentx.observability import MemoryExporter, Observability
from agentx.persistence import DatabaseSettings, open_database
from agentx.research.context import Context, Inputs
from agentx.research.model import UPDATE, Dossier
from agentx.research.report import chinese, report
from agentx.research.service import LIMITS, Research
from agentx.study.experiment import _trace
from agentx.study.materials import PackageReader

WRITE = ("create", "update")


def arguments(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("demo", help="合成示例，无外部调用")
    for name in (*WRITE, "preview", "show", "history", "diff"):
        command = modes.add_parser(name, allow_abbrev=False)
        command.add_argument("--plan", type=Path, action="append", required=True)
        command.add_argument("--confirm-local-mysql", action="store_true", required=True)
        command.add_argument("--json", action="store_true")
        if name == "show":
            command.add_argument("--version", type=int)
        if name in WRITE:
            command.add_argument("--confirm-codex", action="store_true", required=True)
            command.add_argument("--model", required=True)
            command.add_argument("--codex", type=Path, required=True)
            command.add_argument("--root", type=Path, required=True)
            recovery = command.add_mutually_exclusive_group()
            recovery.add_argument("--attempt", type=int, choices=range(1, 9), default=1)
            recovery.add_argument("--confirm-rollback", action="store_true")
    return parser.parse_args(argv)


def selected(args) -> Inputs:
    size = getattr(args, "version", None)
    size = len(args.plan) if size is None else size
    if (
        not 1 <= size <= len(args.plan)
        or (args.mode == "create" and size != 1)
        or (args.mode == "update" and size < 2)
    ):
        raise Rejected("invalid version or plan sequence")
    readers = tuple(
        PackageReader(path, allow_model=args.mode in WRITE or args.mode == "preview")
        for path in args.plan[:size]
    )
    plan = readers[0].plan
    if any((r.plan.symbol, r.plan.company) != (plan.symbol, plan.company) for r in readers):
        raise Rejected("different subject")
    dossier = Dossier(
        research=plan.research, topic=plan.topic, subjects=(f"{plan.symbol} {plan.company}",)
    )
    return Inputs(dossier, tuple(reader.review for reader in readers), readers)


async def execute(args, sessions) -> dict:
    inputs = selected(args)
    if args.mode not in WRITE:
        async with Observability(stream=StringIO()) as obs:
            history, states = await Research(sessions, obs).read(inputs)
            if args.mode != "preview":
                return report(history, states, args.mode)
            inputs.authorize(history, share=True)
            n = len(history.batches)
            if len(states) < n - 1:
                raise Conflict("missing predecessor")
            ctx = Context(inputs.dossier, history, states[n - 2] if n > 1 else None)
            wire = encode(
                [UPDATE.instructions, encode(ctx.data()), UPDATE.result.model_json_schema()]
            )
            size = len(wire.encode())
            if size > LIMITS.input_bytes:
                raise ModelError("context")
            return dict(
                version=n,
                committed=len(states) == n,
                evidence=len(history.entries),
                available_assessments=len(ctx.assessments),
                fresh_assessments=len(ctx.fresh),
                added=len(ctx.added),
                reassessed=len(ctx.reassessed),
                wire_bytes=size,
                input_digest=fingerprint([UPDATE.identity, wire, LIMITS.output_tokens]),
            )
    review = inputs.reviews[-1]
    directory = claim(private_dir(private_dir(args.root) / "runs"), 999)
    provider = CodexCLI(
        args.codex,
        args.model,
        args.root,
        research=review.research,
        run=review.run,
        invocation=int(directory.name),
        slot_limit=8,
        prior_calls=args.attempt - 1,
    )
    exporter = MemoryExporter(128)
    outcome = "unconfirmed"
    with exclusive(directory / "log.jsonl") as stream:
        obs = Observability(stream=stream, exporter=exporter)
        try:
            async with obs:
                app = Research(sessions, obs)
                state, duplicate = await app.update(
                    inputs,
                    provider,
                    attempt=args.attempt,
                    confirmed_rollback=args.confirm_rollback,
                )
                history, states = await app.read(inputs)
                if state != states[-1]:
                    raise Rejected("receipt mismatch")
                data = report(
                    history, states, "diff" if state.version > 1 else "show", duplicate
                )
                outcome = "duplicate" if duplicate else "committed"
                return data
        except ModelError as exc:
            outcome = exc.args[0]
            raise
        finally:
            preserve(directory / "trace.json", _trace(exporter, obs))
            preserve(
                directory / "status.json",
                dict(
                    research=review.research,
                    run=review.run,
                    attempt=args.attempt,
                    outcome=outcome,
                    slots=provider.slots,
                    slot_limit=provider.slot_limit,
                    limits=LIMITS.model_dump(),
                ),
            )


async def run(args):
    if args.mode == "demo":
        from agentx.research.demo import demo

        return await demo()
    db = DatabaseSettings.from_env("app")
    if (
        db.host != "127.0.0.1"
        or db.database != "agentx_round06"
        or db.username.casefold() == "root"
    ):
        raise PermissionError("isolated local database required")
    async with open_database(db) as sessions:
        data = await execute(args, sessions)
    return encode(data) if args.json or args.mode == "preview" else chinese(data)


def main():
    args = arguments()
    try:
        print(asyncio.run(run(args)))
        return 0
    except ModelError as exc:
        reason = exc.args[0]
    except PermissionError:
        reason = "denied"
    except Conflict:
        reason = "reconcile_original_request"
    except (ValueError, TypeError, OSError, RecursionError, KeyError):
        reason = "invalid_input_or_history"
    except Exception:
        reason = "unconfirmed_check_original_receipt"
    print(encode({"failure": reason}), file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
