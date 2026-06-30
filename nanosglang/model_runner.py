from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM

from nanosglang.config import RuntimeConfig
from nanosglang.request import Request


class ModelRunner:
    """Runs Llama prefill/decode with Hugging Face Transformers.

    Scheduler decides which requests run. ModelRunner turns that decision into
    model calls. Keeping this boundary explicit is the main teaching point.
    """

    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self.device = config.resolved_device()
        dtype = self._resolve_dtype(config.dtype)
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_path,
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=dtype,
        )
        self.model.eval()
        self.model.to(self.device)

    def _resolve_dtype(self, dtype: str) -> torch.dtype | None:
        if dtype == "auto":
            return torch.bfloat16 if self.config.resolved_device() == "cuda" else torch.float32
        if dtype == "float16":
            return torch.float16
        if dtype == "bfloat16":
            return torch.bfloat16
        if dtype == "float32":
            return torch.float32
        raise ValueError(f"Unsupported dtype: {dtype}")

    @torch.inference_mode()
    def run_prefill(self, requests: list[Request]) -> list[int]:
        next_tokens: list[int] = []
        for req in requests:
            input_ids = torch.tensor([req.prompt_token_ids], device=self.device)
            outputs = self.model(input_ids=input_ids, use_cache=True)
            req.past_key_values = outputs.past_key_values
            next_tokens.append(self.sample(outputs.logits[:, -1, :], req.sampling_params.temperature, req.sampling_params.top_p))
        return next_tokens

    @torch.inference_mode()
    def run_decode(self, requests: list[Request]) -> list[int]:
        next_tokens: list[int] = []
        for req in requests:
            token = req.last_generated_token
            if token is None:
                raise RuntimeError("decode request has no generated token")
            input_ids = torch.tensor([[token]], device=self.device)
            outputs = self.model(input_ids=input_ids, past_key_values=req.past_key_values, use_cache=True)
            req.past_key_values = outputs.past_key_values
            next_tokens.append(self.sample(outputs.logits[:, -1, :], req.sampling_params.temperature, req.sampling_params.top_p))
        return next_tokens

    def sample(self, logits: torch.Tensor, temperature: float, top_p: float) -> int:
        logits = logits[0].float()
        if temperature <= 0:
            return int(torch.argmax(logits).item())
        probs = torch.softmax(logits / temperature, dim=-1)
        if top_p < 1.0:
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            keep = cumulative <= top_p
            keep[0] = True
            filtered = sorted_probs * keep
            filtered = filtered / filtered.sum()
            choice = torch.multinomial(filtered, num_samples=1)
            return int(sorted_indices[choice].item())
        return int(torch.multinomial(probs, num_samples=1).item())
