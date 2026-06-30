from __future__ import annotations

from dataclasses import dataclass


DEFAULT_MODEL_PATH = "/data/llama-3.2/Llama-3.2-1B-Instruct/"


@dataclass(slots=True)
class RuntimeConfig:
    """Small set of knobs for the teaching runtime.

    Real SGLang has many server, memory, and kernel options. nanosglang keeps only
    the options that help explain the request lifecycle.
    """

    model_path: str = DEFAULT_MODEL_PATH
    device: str = "auto"
    dtype: str = "auto"
    max_num_seqs: int = 8
    max_new_tokens: int = 64
    enable_radix_cache: bool = True

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
