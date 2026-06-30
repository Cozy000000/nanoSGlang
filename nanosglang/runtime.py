from __future__ import annotations

from itertools import count
from typing import Iterable

from nanosglang.config import RuntimeConfig
from nanosglang.model_runner import ModelRunner
from nanosglang.radix_cache import RadixCache
from nanosglang.request import GenerationOutput, Request, SamplingParams
from nanosglang.scheduler import Scheduler
from nanosglang.tokenizer_manager import TokenizerManager


class Runtime:
    """Main entry point: add requests, step scheduler, decode outputs."""

    def __init__(
        self,
        model_path: str | None = None,
        config: RuntimeConfig | None = None,
        model_runner: ModelRunner | None = None,
    ) -> None:
        self.config = config or RuntimeConfig()
        if model_path is not None:
            self.config.model_path = model_path
        self.tokenizer_manager = TokenizerManager(self.config.model_path)
        self.scheduler = Scheduler(self.config, self.tokenizer_manager.eos_token_ids)
        self.radix_cache = RadixCache() if self.config.enable_radix_cache else None
        self.model_runner = model_runner or ModelRunner(self.config)
        self._request_ids = count()

    def add_request(
        self,
        prompt: str,
        sampling_params: SamplingParams | None = None,
        add_special_tokens: bool = True,
    ) -> Request:
        params = sampling_params or SamplingParams(max_new_tokens=self.config.max_new_tokens)
        token_ids = self.tokenizer_manager.encode(prompt, add_special_tokens=add_special_tokens)
        req = Request(next(self._request_ids), prompt, token_ids, params)
        if self.radix_cache is not None:
            req.prefix_cache_hit = self.radix_cache.insert(token_ids)
        self.scheduler.add_request(req)
        return req

    def step(self) -> str:
        phase, requests = self.scheduler.schedule()
        if not requests:
            return phase
        if phase == "prefill":
            token_ids = self.model_runner.run_prefill(requests)
        elif phase == "decode":
            token_ids = self.model_runner.run_decode(requests)
        else:
            token_ids = []
        self.scheduler.postprocess(phase, requests, token_ids)
        return phase

    def generate(
        self,
        prompts: str | Iterable[str],
        sampling_params: SamplingParams | None = None,
    ) -> GenerationOutput | list[GenerationOutput]:
        single = isinstance(prompts, str)
        prompt_list = [prompts] if single else list(prompts)
        requests = [self.add_request(prompt, sampling_params) for prompt in prompt_list]
        while any(req.status.value != "finished" for req in requests):
            self.step()
        outputs = [self._build_output(req) for req in requests]
        return outputs[0] if single else outputs

    def chat(
        self,
        messages: list[dict[str, str]],
        sampling_params: SamplingParams | None = None,
    ) -> GenerationOutput:
        prompt = self.tokenizer_manager.apply_chat_template(messages)
        req = self.add_request(prompt, sampling_params, add_special_tokens=False)
        while req.status.value != "finished":
            self.step()
        return self._build_output(req)

    def _build_output(self, req: Request) -> GenerationOutput:
        text = self.tokenizer_manager.decode(req.generated_token_ids)
        reason = "length"
        if req.generated_token_ids and req.generated_token_ids[-1] in self.tokenizer_manager.eos_token_ids:
            reason = "eos"
        return GenerationOutput(
            request_id=req.request_id,
            prompt=req.prompt,
            text=text,
            token_ids=req.generated_token_ids.copy(),
            finish_reason=reason,
            prefix_cache_hit=req.prefix_cache_hit,
        )
