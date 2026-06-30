from nanosglang import Runtime, RuntimeConfig, SamplingParams, system, user


if __name__ == "__main__":
    config = RuntimeConfig(
        model_path="/data/llama-3.2/Llama-3.2-1B-Instruct/",
        device="cuda",
        dtype="bfloat16",
    )
    rt = Runtime(config=config)
    print(f"device: {rt.model_runner.device}")
    out = rt.chat(
        [
            system("你是一个回答很简洁的助手。"),
            user("用两句话解释 SGLang 的核心思想。"),
        ],
        SamplingParams(max_new_tokens=64, temperature=0.7),
    )
    print(out.text)
