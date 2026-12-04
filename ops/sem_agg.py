"""组级语义聚合（对应 LOTUS 的 ``sem_agg``）。

语义：``sem_agg(df, "review_text", "总结成三个优缺点", group_key="parent_asin")``
      → 每个分组产出一条结构化结果。

与 ``sem_filter`` 的区别：
  * filter 是一行 → 一个布尔（行级）
  * agg 是一个列表 → 一个值（组级）

前缀复用要点：固定指令在最前，组内共有信息（类目/商品）其次，条目列表放最后。
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from engine.client import SGLangClient, SGLangConfig
from interfaces import Engine

__all__ = ["AGG_SCHEMA", "build_agg_prompt", "sem_agg"]

AGG_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "pros": {"type": "array", "items": {"type": "string"}},
        "cons": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary"],
}


def build_agg_prompt(
    instruction: str,
    items: Sequence[str],
    *,
    context: Mapping[str, Any] | None = None,
    max_items: int = 50,
    max_chars: int = 12000,
) -> str:
    """拼一条聚合 prompt：固定指令 → 组上下文 → 条目列表。"""
    head = (
        "你是数据分析助手。\n"
        f"任务：{instruction}\n"
        "输出严格 JSON，字段 summary（字符串）为总结，pros / cons（字符串数组）为优点与缺点。\n"
        "只输出 JSON，不要解释，不要输出代码块。"
    )

    ctx_text = ""
    if context:
        ctx_text = "\n".join(f"{k}：{v}" for k, v in context.items())

    lines: list[str] = []
    used = 0
    for i, item in enumerate(list(items)[:max_items], 1):
        text = str(item).strip().replace("\n", " ")
        if used + len(text) > max_chars:
            lines.append(f"...（其余 {len(items) - i + 1} 条已省略）")
            break
        lines.append(f"{i}. {text}")
        used += len(text)

    return f"{head}\n\n{ctx_text}\n\n共 {len(lines)} 条记录：\n" + "\n".join(lines)


def sem_agg(
    df: Any,
    col: str,
    instruction: str,
    *,
    group_key: str | Sequence[str] | None = None,
    context_cols: Sequence[str] = (),
    engine: Engine | None = None,
    schema: Mapping[str, Any] | None = None,
    concurrency: int = 32,
    max_new_tokens: int = 256,
    max_items: int = 50,
    max_chars: int = 12000,
) -> Any:
    """按分组做自然语言聚合。

    Args:
        df: pandas DataFrame。
        col: 被聚合的文本列。
        instruction: 自然语言指令，例如 "把评论总结成三个优缺点"。
        group_key: 分组列；``None`` 表示整表一组。
        context_cols: 作为组上下文拼进 prompt 的列（取每组第一行的值）。
        engine: 引擎；``None`` 时用默认 SGLang 客户端。
        schema: 输出 schema，默认 :data:`AGG_SCHEMA`。
        concurrency: 并发度。
        max_new_tokens: 输出上限（结构化汇总通常 128–512）。
        max_items / max_chars: 每组最多取多少条、多少字符，防止超出上下文。

    Returns:
        每个分组一行：``group_key 列 + result（解析后的 dict）+ ok``。
    """
    import pandas as pd  # 延迟导入

    schema = dict(schema or AGG_SCHEMA)
    keys = [group_key] if isinstance(group_key, str) else list(group_key or [])
    engine = engine or SGLangClient(SGLangConfig())

    jobs: list[tuple[tuple[Any, ...], str]] = []
    if keys:
        for key, group in df.groupby(keys, sort=False, dropna=False):
            key_tuple = key if isinstance(key, tuple) else (key,)
            ctx = {}
            for c in context_cols:
                if c in group.columns:
                    ctx[c] = group[c].iloc[0]
            jobs.append((key_tuple, build_agg_prompt(
                instruction, group[col].tolist(), context=ctx,
                max_items=max_items, max_chars=max_chars)))
    else:
        ctx = {}
        for c in context_cols:
            if c in df.columns:
                ctx[c] = df[c].iloc[0]
        jobs.append(((), build_agg_prompt(
            instruction, df[col].tolist(), context=ctx,
            max_items=max_items, max_chars=max_chars)))

    prompts = [p for _, p in jobs]
    results = engine.generate(prompts, schema, concurrency=concurrency,
                              max_new_tokens=max_new_tokens)

    records: list[dict[str, Any]] = []
    for key_tuple, res in zip((k for k, _ in jobs), results):
        record: dict[str, Any] = dict(zip(keys, key_tuple))
        record["result"] = res.data if res.ok else None
        record["ok"] = bool(res.ok)
        record["error"] = None if res.ok else res.error
        records.append(record)

    return pd.DataFrame.from_records(records)
