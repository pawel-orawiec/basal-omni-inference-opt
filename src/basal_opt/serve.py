"""Serve basal with the default RTX 3090 configuration (ADR-0005, row E0v+compile+ple-offload).

The pinned `basal.server` runs as usual, with every one of its flags available. This launcher
adds, before the server takes requests:

- the eager engine with the measured flags (`--mode eager --eager-forward basal --orders 1
  --dtype bfloat16 --media on`) and upstream's `--ple-offload on`, which keeps the per-layer
  embedding table in pinned host memory;
- memory-efficient BF16 SDPA in the vision tower only (ADR-0002 Decision 1);
- `torch.compile` (mode `default`) of the vision stage (ADR-0002 Decision 4).

uvicorn binds its own host and port, so accepted connections get `TCP_NODELAY`. The B0 harness's
listener stall does not apply here.

    python -m basal_opt.serve --model /path/to/verified/snapshot [--host ...] [--port ...]
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from contextlib import ExitStack
from typing import Any

DEFAULT_FLAGS: dict[str, str] = {
    "--mode": "eager",
    "--eager-forward": "basal",
    "--orders": "1",
    "--dtype": "bfloat16",
    "--media": "on",
    "--ple-offload": "on",
}
VISION_ATTENTION = "efficient_bf16"
VISION_COMPILE = "default"


def server_args(argv: Sequence[str]) -> list[str]:
    """`argv` plus the default flags. A conflicting value for a default flag is refused."""
    given: dict[str, str] = {}
    for index, item in enumerate(argv):
        flag, sep, value = item.partition("=")
        if flag in DEFAULT_FLAGS:
            if not sep:
                if index + 1 >= len(argv):
                    raise SystemExit(f"{flag} needs a value")
                value = argv[index + 1]
            given[flag] = value
    for flag, value in given.items():
        if value != DEFAULT_FLAGS[flag]:
            raise SystemExit(
                f"{flag} {value}: the default configuration runs {flag} {DEFAULT_FLAGS[flag]}; "
                "run basal.server directly for other configurations"
            )
    extra = [
        item for flag, value in DEFAULT_FLAGS.items() if flag not in given for item in (flag, value)
    ]
    return [*argv, *extra]


def configure(srv: Any, stack: ExitStack) -> None:
    """Apply the vision patches to a constructed eager server for the server's lifetime."""
    from basal_opt.runners.vision_attention import vision_attention
    from basal_opt.runners.vision_compile import vision_compile

    model = srv.backend.model.model
    stack.enter_context(vision_attention(model.vision_tower, VISION_ATTENTION))
    stack.enter_context(vision_compile(model, VISION_COMPILE))


def main(argv: Sequence[str] | None = None) -> None:
    from basal import server

    sys.argv = [sys.argv[0], *server_args(sys.argv[1:] if argv is None else argv)]
    stack = ExitStack()  # never closed: the patches live as long as the process
    base = server.Server

    class DefaultServer(base):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            configure(self, stack)
            print(
                f"basal_opt: vision attention {VISION_ATTENTION}, vision compile "
                f"{VISION_COMPILE}, per-layer embeddings in host memory",
                flush=True,
            )

    server.Server = DefaultServer
    server.main()


if __name__ == "__main__":
    main()
