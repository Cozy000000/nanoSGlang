from __future__ import annotations

from transformers import AutoTokenizer, PreTrainedTokenizerBase


class TokenizerManager:
    """Owns text <-> token conversion, mirroring SGLang's tokenizer boundary."""

    def __init__(self, model_path: str) -> None:
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @property
    def eos_token_ids(self) -> set[int]:
        eos = self.tokenizer.eos_token_id
        if eos is None:
            return set()
        if isinstance(eos, list):
            return set(eos)
        return {int(eos)}

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def apply_chat_template(self, messages: list[dict[str, str]]) -> str:
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
