from __future__ import annotations

from collections import deque

from nanosglang.config import RuntimeConfig
from nanosglang.request import Request, RequestStatus


class Scheduler:
    """Tiny continuous-batching scheduler.

    It alternates between prefill for new requests and decode for running
    requests. This is intentionally much simpler than SGLang, but the state
    transitions are the same ones to understand first.
    """

    def __init__(self, config: RuntimeConfig, eos_token_ids: set[int]) -> None:
        self.config = config
        self.eos_token_ids = eos_token_ids
        self.waiting: deque[Request] = deque()
        self.running: deque[Request] = deque()
        self.finished: list[Request] = []

    def add_request(self, req: Request) -> None:
        req.status = RequestStatus.WAITING
        self.waiting.append(req)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> tuple[str, list[Request]]:
        if self.running:
            return "decode", self._take_from_running()
        if self.waiting:
            return "prefill", self._take_from_waiting()
        return "idle", []

    def _take_from_waiting(self) -> list[Request]:
        batch: list[Request] = []
        while self.waiting and len(batch) < self.config.max_num_seqs:
            req = self.waiting.popleft()
            batch.append(req)
        return batch

    def _take_from_running(self) -> list[Request]:
        batch: list[Request] = []
        while self.running and len(batch) < self.config.max_num_seqs:
            req = self.running.popleft()
            batch.append(req)
        return batch

    def postprocess(self, phase: str, requests: list[Request], token_ids: list[int]) -> None:
        for req, token_id in zip(requests, token_ids):
            req.generated_token_ids.append(token_id)
            if self._is_finished(req, token_id):
                req.status = RequestStatus.FINISHED
                self.finished.append(req)
            else:
                req.status = RequestStatus.RUNNING
                self.running.append(req)

    def _is_finished(self, req: Request, token_id: int) -> bool:
        if token_id in self.eos_token_ids:
            return True
        return req.num_generated_tokens >= req.sampling_params.max_new_tokens
