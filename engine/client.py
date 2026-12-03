"""SGLang 客户端：A 的推理层真实实现。

设计要点
--------
1. **只用标准库**（urllib + concurrent.futures），容器内外都能跑，无第三方依赖。
2. 调用原生 ``/generate``，因为只有它的 ``meta_info`` 带 ``cached_tokens``
   （OpenAI 兼容接口不返回命中数，无法验证重排效果）。
3. 并发用线程池：瓶颈在 GPU，HTTP 是 I/O 等待，线程足够（GIL 不构成问题）。
4. 失败不炸批：单条失败返回 ``ok=False``，由上层决定重试或跳过。

采样参数
--------
``sampling_params.json_schema`` 会传给 SGLang 做 guided decoding（解码期约束）。
若服务端不支持该字段，把 ``SGLangConfig.use_json_schema`` 设为 False，
退化为"生成后校验 + 重试"。
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Sequence

from engine.validate import SchemaError, validate
from interfaces import GenerationResult, JSON

__all__ = ["SGLangConfig", "SGLangClient", "extract_json"]


@dataclass
class SGLangConfig:
    """客户端配置。"""

    base_url: str = "http://127.0.0.1:30000"
    model: str = "default"
    max_new_tokens: int = 64
    timeout_s: float = 180.0
    max_retries: int = 2
    retry_backoff_s: float = 0.5
    use_json_schema: bool = True

    def endpoint(self, path: str) -> str:
        return self.base_url.rstrip("/") + path


def extract_json(text: str) -> JSON | None:
    """从模型输出里抠出 JSON 对象。

    先整体解析；失败则去掉 markdown 代码块、再截取首尾大括号重试。
    """
    if not text:
        return None
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass

    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.rstrip().endswith("```"):
            cleaned = cleaned.rstrip()[:-3]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(cleaned[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _post_json(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        body = response.read().decode("utf-8")
    parsed = json.loads(body)
    if isinstance(parsed, list):  # /generate 有时对批输入返回列表
        parsed = parsed[0]
    return parsed


class SGLangClient:
    """与 :class:`interfaces.Engine` 协议一致的 SGLang 客户端。"""

    def __init__(self, config: SGLangConfig | None = None) -> None:
        self.config = config or SGLangConfig()

    # ------------------------------------------------------------------ #
    # 单条请求
    # ------------------------------------------------------------------ #
    def _one(self, prompt: str, schema: JSON | None, max_new_tokens: int) -> GenerationResult:
        sampling: dict[str, Any] = {"max_new_tokens": max_new_tokens, "temperature": 0.0}
        if schema and self.config.use_json_schema:
            sampling["json_schema"] = json.dumps(schema, ensure_ascii=False)

        payload = {"text": prompt, "sampling_params": sampling}
        url = self.config.endpoint("/generate")
        last_error = "unknown"

        for attempt in range(self.config.max_retries + 1):
            start = time.perf_counter()
            try:
                resp = _post_json(url, payload, self.config.timeout_s)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "ignore")[:200]
                last_error = f"HTTP {exc.code}: {detail}"
            except Exception as exc:  # noqa: BLE001  网络层什么都可能抛
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                text = resp.get("text") or ""
                meta = resp.get("meta_info") or {}
                data = extract_json(text)
                if data is None:
                    last_error = f"输出不是合法 JSON: {text[:120]!r}"
                else:
                    try:
                        if schema:
                            validate(data, schema)
                    except SchemaError as exc:
                        last_error = f"不符合 schema: {exc}"
                    else:
                        return GenerationResult(
                            ok=True,
                            data=data,
                            text=text,
                            prompt_tokens=int(meta.get("prompt_tokens", 0) or 0),
                            cached_tokens=int(meta.get("cached_tokens", 0) or 0),
                            e2e_ms=(time.perf_counter() - start) * 1000,
                        )
            if attempt < self.config.max_retries:
                time.sleep(self.config.retry_backoff_s * (2**attempt))

        return GenerationResult(
            ok=False,
            error=last_error,
            e2e_ms=0.0,
        )

    # ------------------------------------------------------------------ #
    # 批量请求
    # ------------------------------------------------------------------ #
    def generate(
        self,
        prompts: Sequence[str],
        schema: JSON,
        *,
        max_new_tokens: int | None = None,
        concurrency: int = 32,
    ) -> list[GenerationResult]:
        """并发发送，返回与 ``prompts`` 等长、**顺序一致**的结果列表。"""
        if not prompts:
            return []
        n_tokens = max_new_tokens or self.config.max_new_tokens
        workers = max(1, min(concurrency, len(prompts)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self._one, p, schema, n_tokens) for p in prompts]
            return [f.result() for f in futures]

    # ------------------------------------------------------------------ #
    # 运维辅助
    # ------------------------------------------------------------------ #
    def health(self) -> bool:
        try:
            with urllib.request.urlopen(self.config.endpoint("/health"), timeout=10) as r:
                return r.status == 200
        except Exception:  # noqa: BLE001
            return False

    def flush_cache(self) -> bool:
        """清空 radix cache（实验之间必须调用，保证对照组公平）。"""
        try:
            request = urllib.request.Request(
                self.config.endpoint("/flush_cache"),
                data=b"",
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=30) as r:
                return r.status == 200
        except Exception:  # noqa: BLE001
            return False

    def metrics(self) -> dict[str, float]:
        """抓 /metrics，返回 {指标名: 值}（计数器按名字求和）。"""
        try:
            with urllib.request.urlopen(self.config.endpoint("/metrics"), timeout=30) as r:
                text = r.read().decode("utf-8", "ignore")
        except Exception:  # noqa: BLE001
            return {}
        out: dict[str, float] = {}
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            try:
                name = line.split("{")[0].split(" ")[0]
                value = float(line.rsplit(" ", 1)[1])
            except (IndexError, ValueError):
                continue
            out[name] = out.get(name, 0.0) + value
        return out
