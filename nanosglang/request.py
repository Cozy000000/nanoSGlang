from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RequestStatus(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass(slots=True)
class SamplingParams:
    max_new_tokens: int = 64
    temperature: float = 0.7
    top_p: float = 1.0


@dataclass(slots=True)
class Request:
    request_id: int
    prompt: str
    prompt_token_ids: list[int]
    sampling_params: SamplingParams
    status: RequestStatus = RequestStatus.WAITING
    generated_token_ids: list[int] = field(default_factory=list)
    past_key_values: Any = None
    prefix_cache_hit: int = 0

    @property
    def total_token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.generated_token_ids

    @property
    def num_generated_tokens(self) -> int:
        return len(self.generated_token_ids)

    @property
    def last_generated_token(self) -> int | None:
        if not self.generated_token_ids:
            return None
        return self.generated_token_ids[-1]


@dataclass(slots=True)
class GenerationOutput:
    request_id: int
    prompt: str
    text: str
    token_ids: list[int]
    finish_reason: str
    prefix_cache_hit: int = 0
