# nanosglang 阅读笔记

## 1. 先抓主线

这个仓库的主线只有一条：

```text
Runtime.generate
-> add_request
-> step
-> schedule
-> run_prefill / run_decode
-> postprocess
-> decode text
```

`Runtime.step()` 是最重要的阅读入口。一轮 step 做三件事：

1. `Scheduler.schedule()` 决定这轮跑 prefill 还是 decode。
2. `ModelRunner` 把请求变成模型调用。
3. `Scheduler.postprocess()` 追加新 token，判断请求是否结束。

## 2. Request 是状态机

`Request` 保存：

- `prompt_token_ids`：原始 prompt。
- `generated_token_ids`：已经生成的 token。
- `past_key_values`：transformers 返回的 KV cache。
- `status`：`WAITING / RUNNING / FINISHED`。
- `prefix_cache_hit`：radix tree 里命中的公共前缀长度。

它不是模型，只是一次生成请求的运行状态。

## 3. Scheduler 做什么

`scheduler.py` 维护两个队列：

- `waiting`：还没 prefill 的请求。
- `running`：已经 prefill，正在 decode 的请求。

如果 `running` 非空，优先 decode；否则从 `waiting` 取一批做 prefill。

这就是 continuous batching 的最小形态：请求不是一次性跑完，而是在很多个 step 里交错推进。

## 4. ModelRunner 做什么

`ModelRunner` 不决定谁跑。它只负责执行：

- `run_prefill()`：把完整 prompt 喂给 Llama，拿到第一个 next-token logits 和 `past_key_values`。
- `run_decode()`：把上一个生成 token 加上 `past_key_values` 喂回模型，生成下一个 token。

真正 SGLang 会在这里接高性能 kernel、paged KV cache、RadixAttention。nanosglang 只保留边界，方便看懂。

## 5. RadixCache 现在是什么

`radix_cache.py` 是教学版 prefix tree。

它能说明：

- 两个 prompt 如果开头 token 相同，就有公共前缀。
- 公共前缀可以被记录下来。
- 真正系统可以借这个结构复用已经算过的 KV cache。

当前版本不做真实 KV 复用，只记录命中长度。

## 6. 推荐阅读顺序

1. `example.py`
2. `nanosglang/runtime.py`
3. `nanosglang/request.py`
4. `nanosglang/scheduler.py`
5. `nanosglang/model_runner.py`
6. `nanosglang/radix_cache.py`
7. `nanosglang/server.py`

每读完一个文件，只回答一个问题：这个模块在主线里负责哪一步。

## 7. GPU 运行

示例默认显式使用 `device="cuda"`。如果看到 `device: cpu`，不是调度逻辑问题，而是当前 Python 进程没有 GPU 权限。先检查：

```bash
python - <<'PY'
import torch
print(torch.cuda.is_available())
print(torch.cuda.device_count())
PY
```

正常 GPU 运行时，`example.py` 会打印：

```text
device: cuda
```
