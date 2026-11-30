import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

PARSER = Path(__file__).resolve().parents[1] / "profiling/parsers/request_ncu.py"


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("request_ncu", PARSER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def launch(
    parser: ModuleType, name: str, stack: str, ns: float, memory: float, sm: float
) -> dict[str, str]:
    row = dict.fromkeys(
        (*parser.TENSOR_OPS, parser.FFMA, parser.FADD, parser.FMUL, parser.TENSOR_PCT), "0"
    )
    row.update(
        {
            "Kernel Name": name,
            parser.NVTX: stack,
            parser.TIME: f"{ns:,.0f}",
            parser.READ: "1,000,000",
            parser.WRITE: "1,000,000",
            parser.DRAM_PCT: str(memory),
            parser.MEMORY_PCT: str(memory),
            parser.SM_PCT: str(sm),
        }
    )
    return row


def test_innermost_stage_and_bound_classification() -> None:
    parser = load()
    vision = (
        '1  "<default domain>:b1_http_capture:none"  "<default domain>:eager_media_backend:none"  '
        '"<default domain>:S4_vision_encoder:none" '
    )
    assert parser.stage(vision) == "S4_vision_encoder"
    assert parser.stage('1  "<default domain>:b1_http_capture:none" ') == "unattributed"
    rows = [
        launch(parser, "softmax", vision, 3000, 80, 30),
        launch(parser, "softmax", vision, 1000, 70, 40),
        launch(parser, "gemm", vision.replace("S4_vision_encoder", "S6_llm_prefill"), 5000, 20, 90),
        launch(parser, "tiny", vision, 2000, 10, 5),
    ]
    summary = parser.summarize(rows, top=2)
    assert [row["kernel"] for row in summary["top_kernels"]] == ["gemm", "softmax"]
    by_name = {row["kernel"]: row for row in summary["top_kernels"]}
    assert by_name["softmax"]["memory_throughput_pct"] == pytest.approx(77.5)
    assert by_name["softmax"]["bound"] == "memory"
    assert by_name["gemm"]["bound"] == "compute"
    assert by_name["gemm"]["stages"] == ["S6_llm_prefill"]
    assert summary["remaining_kernels"] == {
        "distinct_kernels": 1,
        "launches": 1,
        "duration_fraction": pytest.approx(2 / 11),
    }
    shares = summary["stages"]["S4_vision_encoder"]["duration_fraction_by_bound"]
    assert shares == {"latency": pytest.approx(1 / 3), "memory": pytest.approx(2 / 3)}
    assert summary["kernel_duration_sum_us"] == pytest.approx(11.0)
