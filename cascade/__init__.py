"""大小模型级联路由模块（成员 C：Cascade Router）。

设计依据：
    * LOTUS（PVLDB 2025）：Model Cascade + 统计置信度校准（双阈值路由）。
    * 严格遵循 ``interfaces.py`` 契约：对外暴露符合 ``Router`` 协议的
      :class:`CascadeRouter` 与 :func:`cascade_route`，只交换行数据与索引，
      不触碰 prompt 拼装，不修改传入 ``rows``。

模块结构：
    * ``cascade.scorer``       — 可插拔代理模型打分器（Cross-Encoder / 小 LLM / Embedding / Mock）
    * ``cascade.calibration``  — 双阈值校准（精确搜索 + LOTUS Hoeffding 统计保证）与权衡曲线
    * ``cascade.router``       — 符合 ``interfaces.Router`` 协议的级联路由器
    * ``cascade.sample_data``  — 成员 D 评测集到位前的内置双语电商评论开发集
"""

from __future__ import annotations

from cascade.calibration import (
    CalibrationConfig,
    CalibrationResult,
    CrossValSummary,
    TradeoffPoint,
    calibrate_lotus_hoeffding,
    calibrate_thresholds,
    cross_validate_calibration,
    evaluate_dual_threshold,
    sweep_tradeoff_curve,
)
from cascade.router import CascadeRouter, RouteStats, cascade_route
from cascade.sample_data import DEFAULT_PREDICATE, get_builtin_eval_rows
from cascade.scorer import (
    EmbeddingScorer,
    MockScorer,
    ProxyScorer,
    RerankerScorer,
    SmallLLMScorer,
    extract_text,
)

__all__ = [
    "ProxyScorer",
    "MockScorer",
    "RerankerScorer",
    "SmallLLMScorer",
    "EmbeddingScorer",
    "extract_text",
    "CalibrationConfig",
    "CalibrationResult",
    "CrossValSummary",
    "TradeoffPoint",
    "evaluate_dual_threshold",
    "calibrate_thresholds",
    "calibrate_lotus_hoeffding",
    "cross_validate_calibration",
    "sweep_tradeoff_curve",
    "RouteStats",
    "CascadeRouter",
    "cascade_route",
    "DEFAULT_PREDICATE",
    "get_builtin_eval_rows",
]
