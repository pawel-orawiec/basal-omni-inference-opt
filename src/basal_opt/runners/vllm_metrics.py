"""Named, measurement-only RPCs installed in the vLLM CUDA worker."""

import os
from typing import Any

import torch

# vLLM calls the tower's patch embedder and encoder directly, never `vision_tower.forward`.
VISION_RANGES = (
    ("vision_tower.encoder", "S4_vision_encoder"),
    ("embed_vision", "S5a_image_projection"),
)


class WorkerMetrics:
    def reset_benchmark_gpu_memory(self) -> int:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        return os.getpid()

    def peak_benchmark_gpu_memory(self) -> int:
        torch.cuda.synchronize()
        return int(torch.cuda.max_memory_allocated())

    def allocated_gpu_memory(self) -> int:
        torch.cuda.synchronize()
        return int(torch.cuda.memory_allocated())

    def install_vision_ranges(self) -> list[str]:
        """Wrap the vision encoder and projector in NVTX ranges and count encoder calls."""
        model = getattr(self, "model_runner").get_model()
        self.vision_tower_calls = 0
        installed = []
        for attribute, label in VISION_RANGES:
            module = model
            for part in attribute.split("."):
                module = getattr(module, part, None)
            if module is None:
                continue

            def push(_module: Any, _inputs: Any, label: str = label) -> None:
                if label == "S4_vision_encoder":
                    self.vision_tower_calls += 1
                torch.cuda.nvtx.range_push(label)

            def pop(_module: Any, _inputs: Any, _output: Any) -> None:
                torch.cuda.nvtx.range_pop()

            module.register_forward_pre_hook(push)
            module.register_forward_hook(pop)
            installed.append(attribute)
        return installed

    def vision_tower_call_count(self) -> int:
        return int(getattr(self, "vision_tower_calls", -1))

    def start_cuda_profiler(self) -> int:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        return os.getpid()

    def stop_cuda_profiler(self) -> int:
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        return os.getpid()
