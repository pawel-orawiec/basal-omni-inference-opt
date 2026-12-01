"""Gate B5: every reproduce command in the READMEs names an existing script and options it accepts.

Commands are read from fenced bash blocks (continuation lines joined). A Python script accepts an
option when the option's literal appears in its own source or in a function or constant it imports
by name from a sibling module (shared parsers), not anywhere in that sibling; a shell wrapper
accepts one when its text names it. No script is executed, so
GPU- and board-only scripts are checked in the CPU environment too.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
READMES = sorted(
    p
    for p in ROOT.glob("**/README.md")
    if not {".venv", "build", ".pytest_cache", "node_modules"} & set(p.relative_to(ROOT).parts)
)
FENCE = re.compile(r"```(?:bash|sh)\n(.*?)```", re.S)
INVOCATION = re.compile(r"((?:benchmarks|profiling)/[\w/.-]+\.(?:py|sh))([^;|&]*)")
OPTION = re.compile(r"(?<![\w-])(--[a-z][\w-]*)")


def invocations() -> list[tuple[str, str, tuple[str, ...]]]:
    found = []
    for readme in READMES:
        for block in FENCE.findall(readme.read_text()):
            for line in re.sub(r"\\\n\s*", " ", block).splitlines():
                if line.lstrip().startswith("#"):
                    continue
                for match in INVOCATION.finditer(line):
                    options = tuple(sorted(set(OPTION.findall(match.group(2)))))
                    found.append((str(readme.relative_to(ROOT)), match.group(1), options))
    return found


def imported_definitions(script: Path) -> str:
    """Source of the top-level definitions `script` imports by name from sibling scripts."""
    parts = []
    for node in ast.parse(script.read_text()).body:
        if not isinstance(node, ast.ImportFrom) or node.module is None or node.level:
            continue
        sibling = script.parent / f"{node.module}.py"
        if not sibling.exists():
            continue
        source = sibling.read_text()
        wanted = {alias.name for alias in node.names}
        for item in ast.parse(source).body:
            names = (
                {item.name}
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                else {t.id for t in getattr(item, "targets", []) if isinstance(t, ast.Name)}
            )
            if names & wanted:
                parts.append(ast.get_source_segment(source, item) or "")
    return "\n".join(parts)


def accepted_text(script: Path) -> str:
    text = script.read_text()
    if script.suffix == ".py":
        text += imported_definitions(script)
    return text


def test_sibling_options_come_only_from_imported_definitions() -> None:
    # score_b3.py imports helpers from run_bf16.py, which declares --phase; score_b3 does not.
    scripts = ROOT / "benchmarks/scripts"
    assert '"--phase"' in (scripts / "run_bf16.py").read_text()
    assert '"--phase"' not in accepted_text(scripts / "score_b3.py")


CASES = invocations()


def test_readmes_have_commands() -> None:
    assert len(CASES) > 50
    # B0's commands live in the top-level README; B1-B4 keep theirs beside the evidence.
    assert {readme for readme, _, _ in CASES} >= {
        "README.md",
        *(f"artifacts/b{gate}/README.md" for gate in range(1, 5)),
    }


@pytest.mark.parametrize(("readme", "script", "options"), CASES)
def test_command_names_existing_script_and_options(
    readme: str, script: str, options: tuple[str, ...]
) -> None:
    path = ROOT / script
    assert path.is_file(), f"{readme}: {script} does not exist"
    text = accepted_text(path)
    quote = '"' if path.suffix == ".py" else ""
    missing = [o for o in options if f"{quote}{o}{quote}" not in text]
    assert not missing, f"{readme}: {script} does not accept {missing}"
