from __future__ import annotations

import argparse
from functools import lru_cache

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from nanosglang import Runtime, RuntimeConfig, SamplingParams
from nanosglang.config import DEFAULT_MODEL_PATH

app = FastAPI(title="nanosglang")
_MODEL_PATH = DEFAULT_MODEL_PATH
_DEVICE = "cuda"
_DTYPE = "bfloat16"


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 64
    temperature: float = 0.7
    top_p: float = 1.0


@lru_cache(maxsize=1)
def get_runtime() -> Runtime:
    return Runtime(config=RuntimeConfig(model_path=_MODEL_PATH, device=_DEVICE, dtype=_DTYPE))


@app.post("/generate")
def generate(req: GenerateRequest) -> dict[str, object]:
    out = get_runtime().generate(
        req.prompt,
        SamplingParams(
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
        ),
    )
    return {
        "text": out.text,
        "token_ids": out.token_ids,
        "finish_reason": out.finish_reason,
        "prefix_cache_hit": out.prefix_cache_hit,
    }


def main() -> None:
    global _MODEL_PATH, _DEVICE, _DTYPE
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    _MODEL_PATH = args.model
    _DEVICE = args.device
    _DTYPE = args.dtype
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
