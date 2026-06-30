from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RadixNode:
    token_id: int | None = None
    count: int = 0
    children: dict[int, "RadixNode"] = field(default_factory=dict)


class RadixCache:
    """Teaching version of SGLang's prefix cache idea.

    This trie records shared token prefixes and reports the longest cached prefix.
    It does not reuse real KV cache yet; the point is to make RadixAttention's
    data structure visible while keeping the runtime easy to read.
    """

    def __init__(self) -> None:
        self.root = RadixNode()

    def longest_prefix(self, token_ids: list[int]) -> int:
        node = self.root
        matched = 0
        for token_id in token_ids:
            child = node.children.get(token_id)
            if child is None:
                break
            node = child
            matched += 1
        return matched

    def insert(self, token_ids: list[int]) -> int:
        hit = self.longest_prefix(token_ids)
        node = self.root
        node.count += 1
        for token_id in token_ids:
            node = node.children.setdefault(token_id, RadixNode(token_id=token_id))
            node.count += 1
        return hit

    def dump(self, max_depth: int = 32) -> list[tuple[list[int], int]]:
        rows: list[tuple[list[int], int]] = []

        def visit(node: RadixNode, path: list[int]) -> None:
            if path:
                rows.append((path.copy(), node.count))
            if len(path) >= max_depth:
                return
            for token_id, child in sorted(node.children.items()):
                path.append(token_id)
                visit(child, path)
                path.pop()

        visit(self.root, [])
        return rows


# 这个文件现在只是“前缀命中统计”，不是真实 KV cache 复用。
#
# 1. Radix tree 在这里存的是什么？
#    存的是 token id 的公共前缀路径。
#    例如两个 prompt token 是：
#      A = [1, 2, 3, 4]
#      B = [1, 2, 9]
#    那么它们共享前缀 [1, 2]。
#    `longest_prefix(B)` 返回 2，表示前 2 个 token 已经在树里出现过。
#
# 2. 这个文件现在没有存什么？
#    没有存真实的 `past_key_values`。
#    也没有存每一层 attention 的 K/V tensor。
#    所以它不能让模型少算 prompt，只能告诉我们“理论上有多少前缀可以复用”。
#
# 3. 现在项目里真正的 KV cache 在哪里？
#    在 `model_runner.py` 里，每个 Request 自己保存：
#      req.past_key_values = outputs.past_key_values
#    这只用于同一个请求的 decode 阶段：
#      prefill 读完整 prompt -> 得到 past_key_values
#      decode 每次只喂上一个 token -> 复用自己的 past_key_values
#
# 4. 这不是跨请求 prefix cache。
#    当前新请求进入 prefill 时，仍然会把完整 prompt 全部送进模型：
#      input_ids = req.prompt_token_ids
#      outputs = model(input_ids=input_ids, use_cache=True)
#    即使 radix tree 发现前缀命中了，也没有把命中的 KV 拿出来给模型用。
#
# 5. 如果要做一个“真的复用前缀 KV”的教学版，逻辑应该变成：
#      cached_len, cached_past = radix_cache.lookup(prompt_token_ids)
#      remaining_ids = prompt_token_ids[cached_len:]
#      outputs = model(
#          input_ids=remaining_ids,
#          past_key_values=cached_past,
#          use_cache=True,
#      )
#      radix_cache.insert(prompt_token_ids, outputs.past_key_values)
#
#    也就是说：
#      公共前缀对应的 KV cache 直接复用；
#      模型只计算没见过的后半段 token。
#
# 6. 真实 SGLang 更复杂。
#    它不是简单保存一整个 `past_key_values` 对象，而是用 radix tree 管理公共前缀，
#    再把前缀节点和底层 KV cache block / page 关联起来。
#    这样多个请求可以共享同一段 prompt 的 KV block，减少重复 prefill 计算。
