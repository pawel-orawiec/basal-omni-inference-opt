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
    parser: ModuleType, name: str, stack: str, ns: float, memory: float, flop: float = 0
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
            parser.SM_PCT: "50",
            parser.TENSOR_OPS[0]: f"{flop:,.0f}",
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
        # 2 MB per launch: 3 us -> 71% of 936 GB/s, 1 us -> above peak, 3.6 us -> 59% (latency).
        launch(parser, "softmax", vision, 3000, 80),
        launch(parser, "softmax", vision, 1000, 70),
        launch(
            parser, "gemm", vision.replace("S4_vision_encoder", "S6_llm_prefill"), 5000, 20, 3e8
        ),
        launch(parser, "tiny", vision, 3600, 10),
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
        "duration_fraction": pytest.approx(3.6 / 12.6),
    }
    shares = summary["stages"]["S4_vision_encoder"]["duration_fraction_by_bound"]
    assert shares == {"latency": pytest.approx(3.6 / 7.6), "memory": pytest.approx(4 / 7.6)}
    assert by_name["gemm"]["roofline_compute_utilization"] == pytest.approx(3e8 / 71e12 / 5e-6)
    assert summary["kernel_duration_sum_us"] == pytest.approx(12.6)
