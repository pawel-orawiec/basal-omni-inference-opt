"""Named, measurement-only RPCs installed in the vLLM CUDA worker."""

import os

import torch


class WorkerMetrics:
    def reset_benchmark_gpu_memory(self) -> int:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        return os.getpid()

    def peak_benchmark_gpu_memory(self) -> int:
        torch.cuda.synchronize()
        return int(torch.cuda.max_memory_allocated())
