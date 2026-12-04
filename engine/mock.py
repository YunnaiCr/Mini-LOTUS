"""MockEngine：不需要 GPU 的确定性假引擎。

用途
----
* B / C / D 在没有显卡、没有模型的环境下先把代码写完、单测跑通；
* A 的算子逻辑（模板、批处理、回填）可以先用它验证，再接真引擎。

确定性
------
输出由 prompt 的 SHA-256 决定：**同样的 prompt 永远得到同样的结果**，
方便队友之间对拍。

缓存模拟
--------
``simulate_cache=True`` 时，会按"与上一条请求的公共前缀"估算 ``cached_tokens``。
这只是论文 PHC 口径（只与上一行比）的下界近似，用于验证模板结构，
**不能**当作真实命中率。
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Mapping, Sequence

from engine.validate import validate
from interfaces import GenerationResult, JSON

__all__ = ["MockEngine"]


def _common_prefix_len(a: str, b: str) -> int:
    for i, (ca, cb) in enumerate(zip(a, b)):
        if ca != cb:
            return i
    return min(len(a), len(b))


def _synth(schema: Mapping[str, Any], seed: int, depth: int = 0) -> Any:
    """按 schema 生成一个合法值；同一 seed 结果固定。"""
    if depth > 8:
        return None
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        values = schema["enum"]
        return values[seed % len(values)]

    type_name = schema.get("type", "object")
    if isinstance(type_name, (list, tuple)):
        type_name = next((t for t in type_name if t != "null"), "string")

    if type_name == "object":
        out: JSON = {}
        for i, (key, sub) in enumerate(schema.get("properties", {}).items()):
            out[key] = _synth(sub, (seed * 131 + i * 17 + 1) % (2**61), depth + 1)
        return out

    if type_name == "array":
        items = schema.get("items", {"type": "string"})
        n = seed % 3
        return [_synth(items, (seed + i + 1) % (2**61), depth + 1) for i in range(n)]

    if type_name == "boolean":
        return bool(seed % 2)
    if type_name == "integer":
        return seed % 100
    if type_name == "number":
        return (seed % 1000) / 10.0
    if type_name == "null":
        return None
    return "mock"


class MockEngine:
    """与 :class:`interfaces.Engine` 同签名的假引擎。"""

    def __init__(
        self,
        latency_ms: float = 1.0,
        fail_every: int = 0,
        simulate_cache: bool = True,
    ) -> None:
        self.latency_ms = latency_ms
        self.fail_every = fail_every
        self.simulate_cache = simulate_cache
        self.calls = 0
        self._last_prompt: str | None = None

    def generate(
        self,
        prompts: Sequence[str],
        schema: JSON,
        *,
        max_new_tokens: int = 64,
        concurrency: int = 32,
    ) -> list[GenerationResult]:
        results: list[GenerationResult] = []
        for prompt in prompts:
            self.calls += 1
            start = time.perf_counter()

            if self.fail_every and self.calls % self.fail_every == 0:
                results.append(
                    GenerationResult(
                        ok=False,
                        error="mock: 注入的失败",
                        prompt_tokens=max(len(prompt) // 2, 1),
                        e2e_ms=(time.perf_counter() - start) * 1000 + self.latency_ms,
                    )
                )
                continue

            digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            seed = int(digest[:16], 16)

            cached = 0
            if self.simulate_cache and self._last_prompt is not None:
                cached = _common_prefix_len(prompt, self._last_prompt) // 2
            self._last_prompt = prompt

            prompt_tokens = max(len(prompt) // 2, 1)
            data = _synth(schema, seed)

            try:
                validate(data, schema)
            except Exception as exc:  # noqa: BLE001
                results.append(
                    GenerationResult(
                        ok=False,
                        error=f"mock 生成的 JSON 不合 schema: {exc}",
                        prompt_tokens=prompt_tokens,
                        cached_tokens=cached,
                        e2e_ms=(time.perf_counter() - start) * 1000 + self.latency_ms,
                    )
                )
                continue

            results.append(
                GenerationResult(
                    ok=True,
                    data=data,
                    text=json.dumps(data, ensure_ascii=False),
                    prompt_tokens=prompt_tokens,
                    cached_tokens=min(cached, prompt_tokens),
                    e2e_ms=(time.perf_counter() - start) * 1000 + self.latency_ms,
                )
            )
        return results

