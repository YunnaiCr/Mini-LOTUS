"""级联路由器（Cascade Router）——严格实现 ``interfaces.Router`` 协议。

接口契约（见 ``interfaces.py`` 与 ``docs/接口说明.md``）：
    * 调用签名：``router(rows, query, threshold) -> RouteResult``
    * 输出三字段：``confident_mask`` / ``values`` / ``rest_idx`` 与 ``rows`` 等长对齐
    * 约束：高置信行输出最终格式 ``{"match": bool}``，低置信行填 ``None``；
      绝不修改传入的 ``rows``。

双阈值路由机制
--------------
对于代理模型给出的概率分数 ``s ∈ [0, 1]`` 与双阈值 ``0 <= tau_low <= tau_high <= 1``：
    * ``s >= tau_high`` → 高置信正样本，直接返回 ``{"match": True}``
    * ``s <= tau_low``  → 高置信负样本，直接返回 ``{"match": False}``
    * ``tau_low < s < tau_high`` → 不确定边界样本，送入 ``rest_idx`` 交大模型复核

与单参数 ``threshold`` 的兼容方式
---------------------------------
``ops/sem_filter.py`` 传入单一浮点数 ``threshold``（默认 0.7）：
    1. 若路由器未配置校准后的非对称双阈值（``tau_low / tau_high`` 为 ``None``），
       自动按置信度下界映射为对称双阈值：
       * ``0.5 < threshold < 1.0`` 时，``tau_high = threshold``，``tau_low = 1.0 - threshold``；
       * ``threshold >= 1.0`` 时用哨兵值 ``(-1, 2)``，全部交大模型复核（0 拦截）；
       * ``threshold <= 0.5`` 时 **抛 ValueError**：``tau_low == tau_high`` 会让中间带宽度归零，
         级联退化成纯代理模型（100% 拦截、0 次大模型调用），属于静默的质量崩塌，
         因此拒绝执行而不是悄悄兜底。
    2. 若通过评测集校准设置了 ``calibrated_thresholds=(tau_low, tau_high)``（或从 JSON 加载），
       在 ``use_calibrated=True`` 时优先采用校准后的非对称双阈值，最大化省调用效果。
"""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from cascade.scorer import MockScorer, ProxyScorer, extract_text
from interfaces import RouteResult

__all__ = ["RouteStats", "CascadeRouter", "cascade_route", "resolve_thresholds"]


@dataclass
class RouteStats:
    """单次级联路由的运行统计，便于实验日志记录与消融分析。"""

    scorer_name: str
    n_rows: int
    n_confident_pos: int
    n_confident_neg: int
    n_routed_to_llm: int
    tau_low: float
    tau_high: float
    score_ms: float

    @property
    def n_confident(self) -> int:
        return self.n_confident_pos + self.n_confident_neg

    @property
    def oracle_call_rate(self) -> float:
        """需要送大模型复核的比例（越低越省算力）。"""
        return self.n_routed_to_llm / self.n_rows if self.n_rows else 0.0

    @property
    def llm_reduction_rate(self) -> float:
        """大模型调用削减率（1 - oracle_call_rate）。"""
        return 1.0 - self.oracle_call_rate

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["n_confident"] = self.n_confident
        data["oracle_call_rate"] = round(self.oracle_call_rate, 4)
        data["llm_reduction_rate"] = round(self.llm_reduction_rate, 4)
        data["score_ms"] = round(self.score_ms, 2)
        return data


def resolve_thresholds(
    threshold: float,
    *,
    tau_low: float | None = None,
    tau_high: float | None = None,
) -> tuple[float, float]:
    """将单阈值或显式双阈值规范化为合法区间 ``(tau_low, tau_high)``。"""
    if tau_low is not None or tau_high is not None:
        lo = 0.0 if tau_low is None else float(tau_low)
        hi = 1.0 if tau_high is None else float(tau_high)
        if not (0.0 <= lo < hi <= 1.0):
            hint = ""
            if lo >= hi:
                hint = (
                    "；注意 lo == hi 会让不确定带宽度归零、完全跳过级联的大模型复核。"
                    "若这是校准器输出的结果，说明校准集上代理模型没有犯错，"
                    "请换更大或更难的校准集后重试。"
                )
            raise ValueError(
                f"双阈值必须满足 0 <= tau_low < tau_high <= 1，收到 ({lo}, {hi}){hint}"
            )
        return lo, hi

    t = float(threshold)
    if t < 0.0 or t > 1.0:
        raise ValueError(f"threshold 必须在 [0.0, 1.0] 范围内，收到 {t}")
    if t >= 1.0:
        # 哨兵值：任何分数都不满足 s >= 2 或 s <= -1，等价于"全部交大模型复核"
        return -1.0, 2.0
    if t <= 0.5:
        raise ValueError(
            f"threshold 必须 > 0.5，收到 {t}。"
            "0.5 会把中间带压成 0（tau_low == tau_high），"
            "导致级联完全跳过对大模型的复核、退化成纯代理模型；"
            "想要全部交大模型请用 1.0，想少送请用 0.6~0.7。"
        )
    return round(1.0 - t, 10), t


class CascadeRouter:
    """大小模型级联路由器（符合 :class:`interfaces.Router` 协议）。

    用法示例::

        # 1) 真实 4070 GPU 代理模型
        scorer = RerankerScorer("BAAI/bge-reranker-v2-m3")
        router = CascadeRouter(scorer=scorer, text_col="review_text")
        out = sem_filter(df, "review_text", predicate, use_cascade=True, router=router)

        # 2) 加载在校准集上拟合好的最优非对称双阈值
        router = CascadeRouter.from_config("cascade_config.json", scorer=scorer)
        out = sem_filter(df, "review_text", predicate, use_cascade=True, router=router)
    """

    def __init__(
        self,
        scorer: ProxyScorer | None = None,
        *,
        text_col: str = "review_text",
        context_cols: Sequence[str] = (),
        tau_low: float | None = None,
        tau_high: float | None = None,
        use_calibrated: bool = True,
        enable_cache: bool = False,
        guaranteed: bool | None = None,
    ) -> None:
        self.scorer: ProxyScorer = scorer if scorer is not None else MockScorer()
        self.text_col = text_col
        self.context_cols = tuple(context_cols)
        self.tau_low = tau_low
        self.tau_high = tau_high
        self.use_calibrated = use_calibrated
        self.enable_cache = enable_cache
        # None = 未知（未做统计校准）；False = 校准未能满足统计目标（会告警）
        self.guaranteed = guaranteed
        self._score_cache: dict[tuple[str, str], float] = {}
        self.last_stats: RouteStats | None = None
        self.last_scores: list[float] = []

    def score_rows(
        self,
        rows: Sequence[Mapping[str, Any]],
        query: str,
    ) -> list[float]:
        """仅运行代理模型打分，返回与 ``rows`` 等长的 ``[0, 1]`` 分数列表。"""
        if not rows:
            return []
        texts = [
            extract_text(r, text_col=self.text_col, context_cols=self.context_cols)
            for r in rows
        ]
        if not self.enable_cache:
            return self.scorer.score(texts, query)

        scores: list[float | None] = [None] * len(texts)
        missing_idx: list[int] = []
        missing_texts: list[str] = []
        for i, text in enumerate(texts):
            key = (query, text)
            if key in self._score_cache:
                scores[i] = self._score_cache[key]
            else:
                missing_idx.append(i)
                missing_texts.append(text)

        if missing_texts:
            computed = self.scorer.score(missing_texts, query)
            for i, text, s in zip(missing_idx, missing_texts, computed):
                self._score_cache[(query, text)] = s
                scores[i] = s

        return [float(s) for s in scores]  # type: ignore[arg-type]

    def route_from_scores(
        self,
        scores: Sequence[float],
        threshold: float = 0.7,
        *,
        tau_low: float | None = None,
        tau_high: float | None = None,
        score_ms: float = 0.0,
    ) -> RouteResult:
        """根据已有分数直接切分双阈值路由（离线校准与单元测试复用）。"""
        use_lo = tau_low if tau_low is not None else (self.tau_low if self.use_calibrated else None)
        use_hi = tau_high if tau_high is not None else (self.tau_high if self.use_calibrated else None)
        lo, hi = resolve_thresholds(threshold, tau_low=use_lo, tau_high=use_hi)

        mask: list[bool] = []
        values: list[dict[str, Any] | None] = []
        rest: list[int] = []
        n_pos = 0
        n_neg = 0

        for i, raw_s in enumerate(scores):
            s = float(raw_s)
            if s >= hi:
                mask.append(True)
                values.append({"match": True})
                n_pos += 1
            elif s <= lo:
                mask.append(True)
                values.append({"match": False})
                n_neg += 1
            else:
                mask.append(False)
                values.append(None)
                rest.append(i)

        self.last_scores = [float(s) for s in scores]
        self.last_stats = RouteStats(
            scorer_name=getattr(self.scorer, "name", type(self.scorer).__name__),
            n_rows=len(scores),
            n_confident_pos=n_pos,
            n_confident_neg=n_neg,
            n_routed_to_llm=len(rest),
            tau_low=lo if lo >= 0 else 0.0,
            tau_high=hi if hi <= 1 else 1.0,
            score_ms=score_ms,
        )
        return RouteResult(
            confident_mask=tuple(mask),
            values=tuple(values),
            rest_idx=tuple(rest),
        )

    def __call__(
        self,
        rows: Sequence[Mapping[str, Any]],
        query: str,
        threshold: float = 0.7,
    ) -> RouteResult:
        """实现 :class:`interfaces.Router` 协议。"""
        start = time.perf_counter()
        scores = self.score_rows(rows, query)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return self.route_from_scores(scores, threshold=threshold, score_ms=elapsed_ms)

    # ------------------------------------------------------------------ #
    # 校准配置持久化（方便与 A 的 run_experiments.py 对接）
    # ------------------------------------------------------------------ #
    def save_config(self, path: str | Path, *, metadata: Mapping[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {
            "scorer_name": getattr(self.scorer, "name", type(self.scorer).__name__),
            "text_col": self.text_col,
            "context_cols": list(self.context_cols),
            "tau_low": self.tau_low,
            "tau_high": self.tau_high,
            "use_calibrated": self.use_calibrated,
            "guaranteed": self.guaranteed,
        }
        if metadata:
            payload["metadata"] = dict(metadata)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def from_config(
        cls,
        path: str | Path,
        *,
        scorer: ProxyScorer | None = None,
        enable_cache: bool = False,
    ) -> "CascadeRouter":
        # utf-8-sig：兼容 Windows 下带 BOM 的配置文件
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        guaranteed = data.get("guaranteed")
        if guaranteed is False:
            warnings.warn(
                f"{path} 的校准结果标记为 guaranteed=False（未满足统计精度目标），"
                "该配置的大模型调用率下限和精度都不受保证，请谨慎使用。",
                RuntimeWarning,
                stacklevel=2,
            )
        return cls(
            scorer=scorer,
            text_col=data.get("text_col", "review_text"),
            context_cols=tuple(data.get("context_cols", ())),
            tau_low=data.get("tau_low"),
            tau_high=data.get("tau_high"),
            use_calibrated=bool(data.get("use_calibrated", True)),
            enable_cache=enable_cache,
            guaranteed=guaranteed,
        )


# 默认单例路由器（未指定 scorer 时退化为轻量 MockScorer，保证函数式 API 开箱即用）
_DEFAULT_ROUTER: CascadeRouter | None = None


def cascade_route(
    rows: Sequence[Mapping[str, Any]],
    query: str,
    threshold: float = 0.7,
    *,
    router: CascadeRouter | None = None,
    scorer: ProxyScorer | None = None,
    text_col: str = "review_text",
    tau_low: float | None = None,
    tau_high: float | None = None,
) -> RouteResult:
    """函数式入口（兼容 ``docs/接口说明.md`` 中的 ``cascade_route(rows, query, threshold)`` 签名）。

    生产环境建议显式实例化一次 :class:`CascadeRouter` 复用已加载到 GPU 的模型，
    避免每次调用重新加载权重。
    """
    global _DEFAULT_ROUTER
    if router is not None:
        return router(rows, query, threshold)
    if scorer is not None or tau_low is not None or tau_high is not None or text_col != "review_text":
        tmp = CascadeRouter(
            scorer=scorer,
            text_col=text_col,
            tau_low=tau_low,
            tau_high=tau_high,
            use_calibrated=(tau_low is not None or tau_high is not None),
        )
        return tmp(rows, query, threshold)
    if _DEFAULT_ROUTER is None:
        _DEFAULT_ROUTER = CascadeRouter(scorer=MockScorer())
    return _DEFAULT_ROUTER(rows, query, threshold)
