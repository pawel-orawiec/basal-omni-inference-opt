"""Command lines recorded in artifacts, written without the user's home folder.

Artifacts record how they were made. The interpreter path and absolute arguments would otherwise
put the home folder (and so the account name) into every committed file. Commands are provenance
and are never read back as paths, so `~` is safe. Python 3.10 compatible (runs on the Jetson).
"""

from __future__ import annotations

import shlex
import sys
from collections.abc import Sequence
from pathlib import Path


def portable(text: str) -> str:
    """`text` with the home folder written as `~`."""
    home = str(Path.home()).rstrip("/")
    if not home or home == "/":
        return text
    return text.replace(home + "/", "~/").replace(home, "~")


def command_line(argv: Sequence[str] | None = None) -> str:
    """The running script's command line (interpreter + argv), shell-quoted, home as `~`."""
    return portable(shlex.join([sys.executable, *(sys.argv if argv is None else argv)]))
