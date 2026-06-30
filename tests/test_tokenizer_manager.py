from nanosglang.tokenizer_manager import TokenizerManager


def test_chat_template_is_encoded_without_duplicate_bos() -> None:
    manager = TokenizerManager("/data/llama-3.2/Llama-3.2-1B-Instruct/")
    prompt = manager.apply_chat_template([{"role": "user", "content": "hello"}])
    token_ids = manager.encode(prompt, add_special_tokens=False)
    assert token_ids[:2] != [manager.tokenizer.bos_token_id, manager.tokenizer.bos_token_id]
    assert token_ids[0] == manager.tokenizer.bos_token_id
