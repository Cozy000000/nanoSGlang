# nanosglang

`nanosglang` 是一个 SGLang 风格的教学仓库。它不追求吞吐，也不复刻完整后端，只保留最适合阅读的主线：请求进入、调度、prefill、decode、postprocess、prefix cache。

默认模型：

```text
/data/llama-3.2/Llama-3.2-1B-Instruct/
```

## 运行

```bash
pip install -e .
CUDA_VISIBLE_DEVICES=0 python example.py
```

`example.py` 显式使用 `device="cuda"` 和 `dtype="bfloat16"`。如果普通沙箱里 PyTorch 看不到 CUDA，需要在有 GPU 权限的终端运行。

HTTP 服务：

```bash
CUDA_VISIBLE_DEVICES=0 python -m nanosglang.server --model /data/llama-3.2/Llama-3.2-1B-Instruct/ --device cuda --dtype bfloat16 --port 8000
curl -X POST http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"用一句话解释 SGLang","max_new_tokens":64}'
```

## 阅读主线

```text
Runtime.generate / Runtime.chat
-> Runtime.add_request
-> Runtime.step
-> Scheduler.schedule
-> ModelRunner.run_prefill / run_decode
-> Scheduler.postprocess
-> TokenizerManager.decode
```

先看 `Runtime.step()`。它对应一轮：

```text
schedule -> run -> postprocess
```

## 目录

```text
nanosglang/
  runtime.py            主循环，阅读入口
  scheduler.py          waiting/running/finished 队列
  request.py            请求状态和采样参数
  model_runner.py       用 transformers 跑 Llama prefill/decode
  tokenizer_manager.py  文本、chat template、token 的边界
  radix_cache.py        教学版 prefix/radix tree
  frontend.py           简化 sglang 风格消息接口
  server.py             最小 FastAPI 服务
examples/
  batch_generate.py
  prefix_cache_demo.py
reading.md
```

## 和真正 SGLang 的关系

保留的概念：

- continuous batching 的请求状态机。
- prefill / decode 分阶段执行。
- session/chat template 的前端边界。
- radix prefix cache 的数据结构直觉。

刻意简化的部分：

- 不写 CUDA kernel。
- 不实现真实 paged KV cache。
- `radix_cache.py` 只做公共前缀统计，不复用真实 KV。
- 单机单卡，模型计算交给 `transformers`。

## 测试

```bash
pytest
python examples/prefix_cache_demo.py
python examples/batch_generate.py
```
