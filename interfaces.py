"""接口契约（Interface Contract）——团队第一周的"宪法"。

冻结后：
  * A（引擎/算子）按本文件的签名对外提供能力；
  * B（GGR 重排）只需实现 Reorderer；
  * C（级联路由）只需实现 Router；
  * D（数据/评测）只需产出符合约定的 DataFrame 与评测集。

设计依据
--------
* 算子语义取自 LOTUS（VLDB 2024）：sem_filter 行级 X→Bool，sem_agg 组级 L[X]→X。
* 重排接口取自 GGR（MLSys 2025）：输出"请求调度"，即行顺序 + 每行字段顺序。
* 级联接口取自 LOTUS 的 model cascade：高置信直接采用，低置信送大模型复核。

约定（务必遵守）
----------------
1. 所有模块之间只交换"行（Mapping）+ 索引（int）"，不交换 prompt 文本。
   prompt 的拼装只发生在 A 内部，这样 B/C 不需要知道模板长什么样。
2. 行索引用 0-based，与 pandas 的 index 保持一致（调用方负责 reset_index）。
3. 任何模块都不得修改传入的 DataFrame。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

__all__ = [
    "JSON",
    "PromptSpec",
    "ReorderPlan",
    "RouteResult",
    "GenerationResult",
    "Engine",
    "Reorderer",
    "Router",
    "BatchInfer",
]

JSON = dict[str, Any]


# --------------------------------------------------------------------------- #
# A 内部：prompt 模板
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PromptSpec:
    """三段式 prompt 模板配置（对应备忘录 Q3a）。

    结构::

        head                       ← 固定头：角色 + 任务 + 输出规则（逐字节一致）
        上下文若干行（context_cols） ← 低基数列，同实体共享
        变量若干行（variable_cols）  ← 高基数列，逐行变化
        tail                       ← 固定收尾，如 "JSON："

    Attributes:
        head: 固定头。**不得**包含时间戳、请求 ID、随机数等逐请求变化的内容，
            否则前缀缓存全部失效。
        context_cols: 低基数列，按 nunique 升序排列（由 B/统计模块给出）。
        variable_cols: 高基数列，放最后。
        tail: 固定收尾。
        sep: 列名与取值之间的分隔符。
        newline: 行分隔符。
    """

    head: str
    context_cols: tuple[str, ...] = ()
    variable_cols: tuple[str, ...] = ()
    tail: str = "\nJSON："
    sep: str = "："
    newline: str = "\n"

    def default_order(self) -> tuple[str, ...]:
        """默认字段顺序：低基数在前，高基数在后。"""
        return (*self.context_cols, *self.variable_cols)

    def validate_row(self, row: Mapping[str, Any]) -> None:
        missing = [c for c in self.default_order() if c not in row]
        if missing:
            raise KeyError(f"行数据缺少字段: {missing}")


# --------------------------------------------------------------------------- #
# B 的输出：请求调度
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ReorderPlan:
    """B（GGR）的输出 = 请求调度。

    Attributes:
        row_order: 行的发送顺序（0-based 行号）。
        field_order: 每行的字段顺序；``None`` 表示沿用 ``PromptSpec`` 的默认顺序。
            这是 Q4 的预留位：第一阶段恒为 ``None``，第三周补实现时 A 无需改代码。
    """

    row_order: tuple[int, ...]
    field_order: tuple[tuple[str, ...], ...] | None = None

    def __post_init__(self) -> None:
        if self.field_order is not None and len(self.field_order) != len(self.row_order):
            raise ValueError(
                f"field_order 长度 {len(self.field_order)} 与 row_order 长度 "
                f"{len(self.row_order)} 不一致"
            )

    def fields_for(self, position: int) -> tuple[str, ...] | None:
        """取第 ``position`` 个待发请求的字段顺序。"""
        if self.field_order is None:
            return None
        return self.field_order[position]


# --------------------------------------------------------------------------- #
# C 的输出：级联路由
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RouteResult:
    """C（级联）的输出。

    Attributes:
        confident_mask: 与行等长的布尔序列，True 表示小模型高置信、直接采用。
        values: 与行等长的结果列表；``confident_mask`` 为 False 的位置填 ``None``。
        rest_idx: 需要送大模型复核的行号（0-based）。
    """

    confident_mask: tuple[bool, ...]
    values: tuple[JSON | None, ...]
    rest_idx: tuple[int, ...]

    def __post_init__(self) -> None:
        n = len(self.confident_mask)
        if len(self.values) != n:
            raise ValueError("values 与 confident_mask 长度不一致")
        if len(self.rest_idx) != sum(1 for m in self.confident_mask if not m):
            raise ValueError("rest_idx 数量必须等于 confident_mask 中 False 的个数")


# --------------------------------------------------------------------------- #
# 引擎输出：单条请求的结果
# --------------------------------------------------------------------------- #
@dataclass
class GenerationResult:
    """单条推理请求的结果，同时承载性能指标（对应 A8）。

    Attributes:
        ok: 是否成功拿到合法 JSON。
        data: 解析后的 JSON 对象；失败为 ``None``。
        text: 原始输出文本（调试用）。
        prompt_tokens: 本次 prompt 的 token 数（服务端统计）。
        cached_tokens: 命中前缀缓存的 token 数（SGLang meta_info.cached_tokens）。
        e2e_ms: 端到端耗时（毫秒）。
        error: 失败原因。
    """

    ok: bool
    data: JSON | None = None
    text: str = ""
    prompt_tokens: int = 0
    cached_tokens: int = 0
    e2e_ms: float = 0.0
    error: str | None = None

    @property
    def new_tokens(self) -> int:
        """实际参与 prefill 的 token 数（论文口径）。"""
        return max(self.prompt_tokens - self.cached_tokens, 0)


# --------------------------------------------------------------------------- #
# 三个可插拔的抽象
# --------------------------------------------------------------------------- #
class Engine(Protocol):
    """推理引擎抽象。真实实现是 SGLang 客户端，测试实现是 MockEngine。"""

    def generate(
        self,
        prompts: Sequence[str],
        schema: JSON,
        *,
        max_new_tokens: int = 64,
    ) -> list[GenerationResult]:
        """批量推理，返回与 ``prompts`` 等长的结果列表。"""
        ...


class BatchInfer(Protocol):
    """A 对上层（sem_filter / sem_agg）暴露的唯一入口。"""

    def __call__(
        self,
        prompts: Sequence[str],
        schema: JSON,
        *,
        concurrency: int = 32,
    ) -> list[GenerationResult]:
        ...


class Reorderer(Protocol):
    """B（GGR）需实现的接口。

    Args:
        rows: 表的行（list of Mapping，按 0..n-1 排列）。
        cols: 参与重排的字段名。
        fd_rules: 函数依赖，如 ``{"product_id": ["category", "shop"]}``，
            表示 product_id 决定 category 与 shop。可为 ``None``。

    Returns:
        ReorderPlan：行顺序 +（可选）每行字段顺序。

    Notes:
        * 不得修改 ``rows``。
        * 若返回的 ``row_order`` 不是 0..n-1 的排列，A 会抛 ValueError。
    """

    def __call__(
        self,
        rows: Sequence[Mapping[str, Any]],
        cols: Sequence[str],
        fd_rules: Mapping[str, Sequence[str]] | None = None,
    ) -> ReorderPlan:
        ...


class Router(Protocol):
    """C（级联）需实现的接口。

    Args:
        rows: 表的行。
        query: 自然语言问题（与 sem_filter / sem_agg 的输入一致）。
        threshold: 置信度阈值，低于阈值送大模型复核。

    Returns:
        RouteResult。
    """

    def __call__(
        self,
        rows: Sequence[Mapping[str, Any]],
        query: str,
        threshold: float,
    ) -> RouteResult:
        ...


# --------------------------------------------------------------------------- #
# 辅助：校验 ReorderPlan 是否合法
# --------------------------------------------------------------------------- #
def validate_reorder_plan(plan: ReorderPlan, n_rows: int) -> None:
    """检查 B 返回的调度是否是一个合法排列。"""
    order = plan.row_order
    if len(order) != n_rows:
        raise ValueError(f"row_order 长度 {len(order)} != 行数 {n_rows}")
    if sorted(order) != list(range(n_rows)):
        raise ValueError("row_order 必须是 0..n-1 的排列")
