"""Explicit, local study command. No model or database during preview."""

import argparse
import asyncio
import sys
from pathlib import Path

from pydantic import ValidationError

from agentx.evidence.materials import Rejected
from agentx.evidence.store import Conflict, Journal
from agentx.llm import ModelError, encode
from agentx.persistence import DatabaseSettings, open_database
from agentx.study.experiment import execute, preview
from agentx.study.materials import PackageReader


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("preview", "run", "show"):
        command = modes.add_parser(name, allow_abbrev=False)
        command.add_argument("--plan", type=Path, required=True)
        command.add_argument("--root", type=Path, required=name != "preview")
        if name != "preview":
            command.add_argument("--confirm-local-mysql", action="store_true", required=True)
        if name == "run":
            command.add_argument("--confirm-codex", action="store_true", required=True)
            command.add_argument("--model", required=True)
            command.add_argument("--codex", type=Path, required=True)
            command.add_argument("--max-calls", type=int, choices=(2, 3), default=2)
    return parser.parse_args()


def _settings(*, reading: bool = False) -> DatabaseSettings:
    db = DatabaseSettings.from_env("app")
    if (
        db.host != "127.0.0.1"
        or db.database != ("agentx_round05" if reading else "agentx_round04")
        or db.username.casefold() == "root"
    ):
        raise PermissionError("isolated local study database required")
    return db


async def run(args: argparse.Namespace) -> dict:
    reader = PackageReader(args.plan, allow_model=args.mode == "run")
    summary = preview(reader)
    if args.mode == "preview":
        return summary
    reading = reader.plan.reading is not None
    if args.mode == "run" and not reading:
        raise PermissionError("new study runs require bounded reading")
    async with open_database(_settings(reading=reading)) as sessions:
        options = (
            dict(executable=args.codex, model=args.model, max_calls=args.max_calls)
            if args.mode == "run"
            else {}
        )
        return await execute(reader, Journal(sessions), args.root, **options)


def main() -> int:
    args = arguments()
    try:
        print(encode(asyncio.run(run(args))))
        return 0
    except ModelError as exc:
        reason = exc.args[0]
    except Conflict:
        reason = "reconcile_prior_run"
    except PermissionError:
        reason = "denied"
    except ValidationError as exc:
        # No input excerpts, raw model errors, dictionary keys or paths on stderr.
        fields = {
            key
            for item in exc.errors(include_input=False, include_context=False)
            for key in item["loc"]
            if isinstance(key, str)
            and key
            in {
                "symbol",
                "company",
                "document",
                "quality",
                "unit",
                "lineage",
                "definition",
                "metric",
                "name",
                "day",
                "start",
                "value",
                "text",
                "period",
                "locator",
                "available_at",
                "published_at",
                "source",
                "basis",
                "inputs",
                "simulated",
                "proposed_at",
                "as_of",
                "hypotheses",
                "schema",
                "topic",
                "reason",
                "ref",
            }
        }
        reason = "invalid_fields_" + "_".join(sorted(fields))
    except Rejected as exc:
        reason = str(exc)
    except (ValueError, TypeError, KeyError, RecursionError, OSError):
        reason = "invalid_input_or_storage"
    except Exception:
        reason = "unconfirmed_check_database_and_private_run"
    print(encode({"failure": reason}), file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
