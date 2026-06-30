from nanosglang.config import RuntimeConfig
from nanosglang.request import Request, RequestStatus, SamplingParams
from nanosglang.scheduler import Scheduler


def make_request(i: int) -> Request:
    return Request(i, "hello", [1, 2, 3], SamplingParams(max_new_tokens=2))


def test_scheduler_prefill_then_decode_then_finish() -> None:
    scheduler = Scheduler(RuntimeConfig(max_num_seqs=2), eos_token_ids={99})
    req = make_request(0)
    scheduler.add_request(req)

    phase, batch = scheduler.schedule()
    assert phase == "prefill"
    assert batch == [req]
    scheduler.postprocess(phase, batch, [10])
    assert req.status == RequestStatus.RUNNING

    phase, batch = scheduler.schedule()
    assert phase == "decode"
    scheduler.postprocess(phase, batch, [11])
    assert req.status == RequestStatus.FINISHED
    assert req.generated_token_ids == [10, 11]
