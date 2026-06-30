from nanosglang.config import RuntimeConfig
from nanosglang.request import SamplingParams
from nanosglang.runtime import Runtime


class FakeRunner:
    def __init__(self) -> None:
        self.prefill_calls = 0
        self.decode_calls = 0

    def run_prefill(self, requests):
        self.prefill_calls += 1
        return [42 for _ in requests]

    def run_decode(self, requests):
        self.decode_calls += 1
        return [43 for _ in requests]


def test_runtime_generate_with_fake_runner() -> None:
    rt = Runtime(
        config=RuntimeConfig(model_path="/data/llama-3.2/Llama-3.2-1B-Instruct/", max_new_tokens=2),
        model_runner=FakeRunner(),
    )
    out = rt.generate("hello", SamplingParams(max_new_tokens=2, temperature=0.0))
    assert out.token_ids == [42, 43]
    assert out.finish_reason == "length"
