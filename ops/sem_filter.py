"""行级语义过滤（对应 LOTUS 的 ``sem_filter``）。

语义：``sem_filter(df, "review_text", "这条评论是否在抱怨物流")``
      → 返回**满足条件的行**（DataFrame 子集）。

流水线：
  1. 可选：先用 C 的 ``cascade_route`` 把高置信行直接定下来（省调用）
  2. 剩下的行交给 B 的 ``ggr_reorder`` 决定发送顺序（让前缀命中）
  3. A 拼 prompt → 调引擎（guided decoding 强制 JSON）→ 回填布尔列

约定：结果与 ``df.index`` 对齐；任何一行失败按 ``on_error`` 处理（默认视为不通过）。
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from engine.client import SGLangClient, SGLangConfig
from interfaces import (
    Engine,
    PromptSpec,
    Reorderer,
    Router,
    validate_reorder_plan,
)
from ops.prompts import build_prompts

__all__ = ["FILTER_SCHEMA", "make_filter_spec", "sem_filter"]

FILTER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"match": {"type": "boolean"}},
    "required": ["match"],
    "additionalProperties": False,
}


# 判定口径（mode）：
#   overall  —— 问题放在 prompt **末尾**，模型读完数据后再回答（默认，实测最准）
#   contains —— 旧行为：问题在头部 + "出现即判 true" 规则（保留用于对照实验）
_HEAD_BASE = (
    "你是数据分析助手，需要对给定的每一行数据做出「是 / 否」判断。\n"
    '输出严格 JSON：{"match": true} 或 {"match": false}，不要输出任何其他内容。'
)
_CONTAINS_RULES = (
    "判断规则：只依据给定条件判断，不要臆测；"
    "只要数据中出现与条件相符的明确表述就判 true（哪怕只涉及一部分），"
    "不要因为语气委婉或只是局部抱怨就判 false；完全无法判断时判 false。"
)
_MODES = ("overall", "contains")


def make_filter_spec(
    predicate: str,
    *,
    text_col: str,
    context_cols: Sequence[str] = (),
    extra_rules: str = "",
    mode: str = "overall",
) -> PromptSpec:
    """按一句自然语言谓词生成 filter 的 prompt 模板。

    默认（``mode="overall"``）把判断问题放在 **prompt 末尾**：模型先读完
    上下文与正文，再看到"这条评论是否……"，实测比把问题放头部准得多
    （低星评论的召回 44% → 92%，高星误报不变）。

    Args:
        predicate: 判断条件，例如 "这条评论是否在抱怨物流"。
        text_col: 被判断的自由文本列（放最后，高基数）。
        context_cols: 低基数列（放前面，利于前缀复用），例如商品/类目。
        extra_rules: 追加的判定规则（仅 contains 口径生效）。
        mode: ``"overall"``（默认，问题在末尾）；``"contains"`` 为旧行为，
            仅用于对照实验。
    """
    if mode not in _MODES:
        raise ValueError(f"mode 只能是 {list(_MODES)}，收到 {mode!r}")

    if mode == "overall":
        head = _HEAD_BASE
        tail = f"\n问题：{predicate}\nJSON："
    else:
        rules = _CONTAINS_RULES + (extra_rules or "")
        head = (
            "你是数据分析助手，需要对给定的每一行数据做出「是 / 否」判断。\n"
            f"判断条件：{predicate}\n"
            f"{rules}\n"
            '输出严格 JSON：{"match": true} 或 {"match": false}，不要输出任何其他内容。'
        )
        tail = "\nJSON："

    return PromptSpec(
        head=head,
        context_cols=tuple(context_cols),
        variable_cols=(text_col,),
        tail=tail,
    )


def _default_engine() -> SGLangClient:
    return SGLangClient(SGLangConfig())


def sem_filter(
    df: Any,
    col: str,
    predicate: str,
    *,
    spec: PromptSpec | None = None,
    context_cols: Sequence[str] = (),
    engine: Engine | None = None,
    reorderer: Reorderer | None = None,
    router: Router | None = None,
    use_ggr: bool = False,
    use_cascade: bool = False,
    cascade_threshold: float = 0.7,
    concurrency: int = 32,
    max_new_tokens: int = 8,
    on_error: str = "drop",
    return_mask: bool = False,
) -> Any:
    """对 ``df[col]`` 按自然语言谓词做行级过滤。

    Args:
        df: pandas DataFrame。
        col: 被判断的文本列。
        predicate: 自然语言条件。
        spec: 自定义模板；``None`` 时用 :func:`make_filter_spec` 生成。
        context_cols: 拼进 prompt 的低基数列（放前面利于前缀复用）。
        engine: 引擎（``None`` 时用默认 SGLang 客户端）。
        reorderer: B 的重排函数；``use_ggr=True`` 时必需。
        router: C 的级联函数；``use_cascade=True`` 时必需。
        cascade_threshold: 级联阈值。
        concurrency: 并发度（实验统一 8）。
        max_new_tokens: 输出上限（布尔结果 8 足够）。
        on_error: 单行失败时的策略，``"drop"``（默认，判为 False）或 ``"keep"``。
        return_mask: 为 True 时返回与 ``df`` 等长的布尔 Series。

    Returns:
        ``df`` 中满足条件的子集；或布尔 mask。
    """
    import pandas as pd  # 延迟导入，保证无 pandas 环境也能 import 本模块

    if spec is None:
        spec = make_filter_spec(predicate, text_col=col, context_cols=context_cols)
    if on_error not in ("drop", "keep"):
        raise ValueError("on_error 只能是 'drop' 或 'keep'")

    rows: list[Mapping[str, Any]] = df.to_dict("records")
    n = len(rows)
    keep = [False] * n
    decided = [False] * n

    to_query = list(range(n))

    # ---- ① 级联：高置信行直接定下来 ----
    if use_cascade:
        if router is None:
            raise ValueError("use_cascade=True 时必须提供 router（C 的 cascade_route）")
        route = router(rows, predicate, cascade_threshold)
        for i, (mask_i, value) in enumerate(zip(route.confident_mask, route.values)):
            if mask_i and isinstance(value, dict) and "match" in value:
                keep[i] = bool(value["match"])
                decided[i] = True
        to_query = [i for i in range(n) if not decided[i]]

    # ---- ② 重排：决定发送顺序 ----
    plan = None
    if to_query:
        if use_ggr:
            if reorderer is None:
                raise ValueError("use_ggr=True 时必须提供 reorderer（B 的 ggr_reorder）")
            sub_rows = [rows[i] for i in to_query]
            plan = reorderer(sub_rows, list(spec.default_order()))
            validate_reorder_plan(plan, len(sub_rows))

        # ---- ③ 拼 prompt 并调用引擎 ----
        engine = engine or _default_engine()
        sub_rows = [rows[i] for i in to_query]
        prompts = build_prompts(sub_rows, spec, plan)
        results = engine.generate(
            prompts, FILTER_SCHEMA, concurrency=concurrency, max_new_tokens=max_new_tokens
        )

        order = plan.row_order if plan is not None else tuple(range(len(sub_rows)))
        for pos, res in enumerate(results):
            orig = to_query[order[pos]]
            if res.ok and isinstance(res.data, dict):
                keep[orig] = bool(res.data.get("match", False))
            else:
                keep[orig] = on_error == "keep"
            decided[orig] = True

    mask = pd.Series(keep, index=df.index, name="sem_filter")
    if return_mask:
        return mask
    return df[mask]
