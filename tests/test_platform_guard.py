import pytest

from basal_opt.common.platform import require_platform_architecture


def test_x86_cannot_claim_jetson(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    with pytest.raises(RuntimeError, match="jetson_edge_verified"):
        require_platform_architecture("jetson_edge_verified")
    require_platform_architecture("rtx3090_server")
