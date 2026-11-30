"""The E0v+compile switch leaves the model alone when off and rejects unknown modes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from basal_opt.runners.vision_compile import vision_compile


def test_off_leaves_the_vision_stage_unchanged() -> None:
    def original() -> str:
        return "eager"

    model = SimpleNamespace(get_image_features=original)
    with vision_compile(model, "off") as stage:
        assert model.get_image_features is original
    assert stage.calls == 0


def test_unknown_mode_is_rejected() -> None:
    with pytest.raises(ValueError), vision_compile(SimpleNamespace(), "reduce-overhead"):
        pass
