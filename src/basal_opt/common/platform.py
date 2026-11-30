"""Platform guards for benchmark artifact producers."""

import platform


def require_platform_architecture(name: str) -> None:
    architecture = platform.machine().lower()
    supported = {
        "jetson_edge_verified": {"aarch64", "arm64"},
        "rtx3090_server": {"x86_64", "amd64"},
    }
    if name not in supported:
        raise ValueError(f"unknown measurement platform {name!r}")
    if architecture not in supported[name]:
        raise RuntimeError(f"{name} requires {sorted(supported[name])}, got {architecture}")
