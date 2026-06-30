from nanosglang import GenerationOutput
from nanosglang import server


class FakeRuntime:
    def generate(self, prompt, sampling_params):
        assert prompt == "hello"
        assert sampling_params.max_new_tokens == 3
        return GenerationOutput(
            request_id=0,
            prompt=prompt,
            text="world",
            token_ids=[1, 2, 3],
            finish_reason="length",
            prefix_cache_hit=0,
        )


def test_generate_handler_with_fake_runtime(monkeypatch) -> None:
    monkeypatch.setattr(server, "get_runtime", lambda: FakeRuntime())
    out = server.generate(
        server.GenerateRequest(prompt="hello", max_new_tokens=3, temperature=0)
    )
    assert out["text"] == "world"
    assert out["token_ids"] == [1, 2, 3]
