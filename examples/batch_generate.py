import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanosglang import Runtime, RuntimeConfig, SamplingParams


if __name__ == "__main__":
    config = RuntimeConfig(
        model_path="/data/llama-3.2/Llama-3.2-1B-Instruct/",
        device="cuda",
        dtype="bfloat16",
    )
    rt = Runtime(config=config)
    print(f"device: {rt.model_runner.device}")
    outputs = rt.generate(
        [
            "用一句话解释 continuous batching。",
            "用一句话解释 prefix cache。",
        ],
        SamplingParams(max_new_tokens=48, temperature=0.0),
    )
    for out in outputs:
        print(f"[{out.request_id}] hit={out.prefix_cache_hit} {out.text}")
