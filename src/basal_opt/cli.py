"""`basal-opt` command line. `basal-opt report` writes the Gate B5 cross-platform summary.

Run from the repository root: it reads `artifacts/b0`-`artifacts/b4` and writes
`artifacts/summary/` (summary.json, report.md, plots/).
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from basal_opt.report.markdown import report_md
from basal_opt.report.plots import write_plots
from basal_opt.report.summary import build


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def report(root: Path, out: Path) -> dict[str, Any]:
    summary, sources = build(root)
    record: dict[str, Any] = {
        **summary,
        "git_commit": _git(root, "rev-parse", "HEAD"),
        "git_dirty": bool(_git(root, "status", "--porcelain", "--untracked-files=no")),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join(["basal-opt", *sys.argv[1:]]),
        "sources": sources.records,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(record, indent=2) + "\n")
    (out / "report.md").write_text(report_md(record, sources.records))
    write_plots(record, out / "plots")
    return record


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="basal-opt", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    rep = commands.add_parser("report", help="write the B5 cross-platform summary")
    rep.add_argument("--root", type=Path, default=Path("."), help="repository root")
    rep.add_argument("--out", type=Path, default=Path("artifacts/summary"))
    args = parser.parse_args(argv)
    if args.command == "report":
        record = report(args.root, args.out)
        count = len(record["sources"])
        print(f"wrote {args.out}/summary.json, report.md, plots/ ({count} sources)")


if __name__ == "__main__":
    main()
