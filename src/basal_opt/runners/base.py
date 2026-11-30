"""Common runner contract for the multimodal decision benchmarks."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Protocol, TypedDict


class DecisionSample(TypedDict):
    sample_id: str
    split: str
    source_group_id: str
    decision_type: str
    state_text: str
    question: str
    options: list[str]
    ground_truth_index: int
    image_relpath: str
    image_sha256: str
    image_width: int
    image_height: int
    image_format: str
    source_name: str
    source_license: str


@dataclass(frozen=True)
class DecisionOutput:
    sample_id: str
    option_logits: tuple[float, ...]
    option_token_ids: tuple[int, ...]
    calibrated_probabilities: tuple[float, ...]
    synchronized_timing_ms: Mapping[str, float] | None = None


class DecisionRunner(Protocol):
    def run(self, samples: Iterable[DecisionSample]) -> Iterator[DecisionOutput]:
        """Yield one result per input, preserving sample order and option order."""
        ...
