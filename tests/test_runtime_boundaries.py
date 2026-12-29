"""CI guard for direct package dependencies. Host wiring lives outside the core."""

import ast
import sys
from importlib.util import resolve_name
from pathlib import Path

import pytest

_GENERIC = {"runtime", "memory", "planner"}
_DOMAINS = {"research", "study", "evidence"}


def _imports(source: str, package: str):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom):
            path = resolve_name("." * node.level + (node.module or ""), package)
            for name in node.names:
                yield path + "." + name.name
        elif isinstance(node, ast.Call) and (
            getattr(node.func, "id", "") in {"__import__", "import_module"}
            or getattr(node.func, "attr", "") == "import_module"
        ):
            yield "<dynamic>"


def violations(source: str, package: str):
    layer = package.split(".")[1]
    for path in _imports(source, package):
        root, _, relative = path.partition(".")
        module = relative.partition(".")[0]
        if root == "<dynamic>":
            yield path
        elif layer in _GENERIC:
            if root == "agentx":
                if module not in (layer, "llm", "observability"):
                    yield path
            elif root == "sqlite3" or (
                root not in sys.stdlib_module_names and root != "pydantic"
            ):
                yield path
        elif root == "agentx" and (module == "runtime" or module.startswith("runtime_")):
            yield path


def test_import_directions_in_source_tree():
    src = Path(__file__).resolve().parents[1] / "src"
    for layer in _GENERIC | _DOMAINS:
        directory = src / "agentx" / layer
        if layer != "planner":
            assert directory.is_dir()
        for file in directory.rglob("*.py"):
            package = ".".join(file.parent.relative_to(src).parts)
            assert not list(violations(file.read_text(), package)), file


@pytest.mark.parametrize(
    "source",
    [
        "from agentx.study import finance",
        "from .. import research",
        "from agentx import study_tools",
        "import agentx.runtime_adapters as adapter",
        "import agentx.memory_sql",
        "from agentx import codex_cli",
        "import datax",
        "from openai import OpenAI",
        "from sqlalchemy import text",
        "import sqlite3",
        "def lazy():\n    import agentx.evidence",
        "__import__('agentx.study')",
    ],
)
def test_counterexamples_in_every_generic_layer(source):
    for layer in _GENERIC:
        assert list(violations(source, "agentx." + layer))


@pytest.mark.parametrize(
    "source",
    [
        "import agentx.runtime as engine",
        "from agentx import runtime",
        "from ..runtime import Task",
        "from agentx.runtime.gateway import Runtime",
    ],
)
def test_reverse_dependencies_are_detected(source):
    for layer in _DOMAINS:
        assert list(violations(source, "agentx." + layer))
