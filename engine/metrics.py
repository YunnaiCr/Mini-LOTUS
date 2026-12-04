"""指标打点（A8）：把一次实验的性能数据收敛成一行 JSON。

用法::

    rec = RecordingEngine(real_engine)
    mask = sem_filter(df, "review", "...", engine=rec)
    m = RunMetrics(name="Exp3", config={"use_ggr": True})
    m.add(rec.results)
    m.wall_s = 12.3
    m.write("results.jsonl")

设计要点
--------
* **双层指标**（备忘录 Q5）：`new_tokens`（算法贡献）与 `wall_s`（业务价值）都要有
* 不侵入算子：用 :class:`RecordingEngine` 包装真实引擎，记录每条结果
* 输出 JSONL，一行一次运行，D 可以直接读去画图
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from interfaces import Engine, GenerationResult, JSON

__all__ = ["RunMetrics", "RecordingEngine", "Timer"]


class Timer:
    """上下文管理器：``with Timer() as t: ...`` → ``t.elapsed``（秒）。"""

    def __init__(self) -> None:
        self.elapsed = 0.0
        self._start = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed = time.perf_counter() - self._start


class RecordingEngine:
    """包装任意 Engine，记录所有 :class:`GenerationResult`。"""

    def __init__(self, inner: Engine) -> None:
        self.inner = inner
        self.results: list[GenerationResult] = []

    def generate(
        self,
        prompts: Sequence[str],
        schema: JSON,
        *,
        max_new_tokens: int = 64,
        concurrency: int = 32,
    ) -> list[GenerationResult]:
        out = self.inner.generate(
            prompts, schema, max_new_tokens=max_new_tokens, concurrency=concurrency
        )
        self.results.extend(out)
        return out

    def flush_cache(self) -> bool:  # noqa: D102 - 透传
        return getattr(self.inner, "flush_cache", lambda: False)()

    def health(self) -> bool:  # noqa: D102 - 透传
        return getattr(self.inner, "health", lambda: True)()


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


@dataclass
class RunMetrics:
    """一次实验运行的完整指标。"""

    name: str
    config: dict[str, Any] = field(default_factory=dict)
    n_rows: int = 0
    n_requests: int = 0
    n_ok: int = 0
    wall_s: float = 0.0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    accuracy: dict[str, Any] | None = None

    # ------------------------------------------------------------------ #
    def add(self, results: Sequence[GenerationResult]) -> "RunMetrics":
        """累加一批请求的结果。"""
        for r in results:
            self.n_requests += 1
            self.prompt_tokens += r.prompt_tokens
            self.cached_tokens += r.cached_tokens
            if r.e2e_ms:
                self.latencies_ms.append(r.e2e_ms)
            if r.ok:
                self.n_ok += 1
        return self

    # ------------------------------------------------------------------ #
    @property
    def n_failed(self) -> int:
        return self.n_requests - self.n_ok

    @property
    def new_tokens(self) -> int:
        """实际参与 prefill 的 token 数（算法口径）。"""
        return max(self.prompt_tokens - self.cached_tokens, 0)

    @property
    def hit_rate(self) -> float:
        return self.cached_tokens / self.prompt_tokens if self.prompt_tokens else 0.0

    @property
    def rows_per_s(self) -> float:
        return self.n_rows / self.wall_s if self.wall_s else 0.0

    @property
    def new_tokens_per_s(self) -> float:
        return self.new_tokens / self.wall_s if self.wall_s else 0.0

    @property
    def latency_stats(self) -> dict[str, float]:
        if not self.latencies_ms:
            return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
        return {
            "mean_ms": round(statistics.fmean(self.latencies_ms), 1),
            "p50_ms": round(_percentile(self.latencies_ms, 0.5), 1),
            "p95_ms": round(_percentile(self.latencies_ms, 0.95), 1),
            "max_ms": round(max(self.latencies_ms), 1),
        }

    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        """转成可 JSON 序列化的字典（一行实验记录）。"""
        return {
            "name": self.name,
            "config": self.config,
            "n_rows": self.n_rows,
            "n_requests": self.n_requests,
            "n_ok": self.n_ok,
            "n_failed": self.n_failed,
            "wall_s": round(self.wall_s, 2),
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "new_tokens": self.new_tokens,
            "hit_rate": round(self.hit_rate, 4),
            "rows_per_s": round(self.rows_per_s, 2),
            "new_tokens_per_s": round(self.new_tokens_per_s, 1),
            "latency": self.latency_stats,
            "accuracy": self.accuracy,
        }

    def write(self, path: str | Path) -> None:
        """追加一行到 JSONL。"""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(self.to_dict(), ensure_ascii=False) + "\n")
