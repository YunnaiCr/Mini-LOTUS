"""最小可运行示例：不用 GPU，直接看前缀复用差异。

    python demo.py
"""

from __future__ import annotations

from engine.mock import MockEngine
from interfaces import PromptSpec, ReorderPlan
from ops.prompts import PrefixStats, build_prompt, build_prompts

HEAD = (
    "你是电商评论分析器。判断评论的情感倾向并抽取抱怨类别。\n"
    "输出严格 JSON，字段 sentiment（positive/negative/neutral）与 complaints"
    "（数组，元素取自 logistics/quality/price）。只输出 JSON。"
)

SPEC = PromptSpec(
    head=HEAD,
    context_cols=("category", "product"),
    variable_cols=("review",),
    tail="\nJSON：",
)

SCHEMA = {
    "type": "object",
    "properties": {
        "sentiment": {"type": "string", "enum": ["positive", "negative", "neutral"]},
        "complaints": {
            "type": "array",
            "items": {"type": "string", "enum": ["logistics", "quality", "price"]},
        },
    },
    "required": ["sentiment", "complaints"],
}

ROWS = [
    {"category": "数码", "product": "A耳机", "review": "物流太慢了"},
    {"category": "数码", "product": "A耳机", "review": "音质还行但续航虚标"},
    {"category": "数码", "product": "B键盘", "review": "手感不错，键帽有毛刺"},
    {"category": "数码", "product": "B键盘", "review": "价格贵了点"},
    {"category": "家居", "product": "C牙刷", "review": "刷头松动"},
    {"category": "家居", "product": "C牙刷", "review": "续航虚标"},
]


def main() -> None:
    print("=" * 72)
    print("① 一条 prompt 长什么样（固定头 + 上下文 + 变量）")
    print("=" * 72)
    p = build_prompt(ROWS[0], SPEC)
    print(p)
    print()

    print("=" * 72)
    print("② 同一批数据，只改行顺序：前缀复用率（不需要 GPU 就能算）")
    print("=" * 72)
    grouped = build_prompts(ROWS, SPEC)                       # 按商品分组
    shuffled = build_prompts(ROWS, SPEC, ReorderPlan(row_order=(0, 2, 4, 1, 3, 5)))

    head_len = len(SPEC.head) + len(SPEC.newline)   # 每条都命中的固定部分
    gs, ss = PrefixStats(), PrefixStats()
    gs.add_many(grouped)
    ss.add_many(shuffled)
    g_avg = gs.total_prefix / gs.pairs
    s_avg = ss.total_prefix / ss.pairs
    print(f"  固定头长度 : {head_len} 字符（每条请求都命中，与顺序无关）")
    print(f"  按商品分组 : 平均公共前缀 {g_avg:6.1f} 字符 → "
          f"超出固定头额外共享 {max(g_avg - head_len, 0):5.1f} 字符")
    print(f"  打散顺序   : 平均公共前缀 {s_avg:6.1f} 字符 → "
          f"超出固定头额外共享 {max(s_avg - head_len, 0):5.1f} 字符")
    print("  ↑ 行序只影响「额外共享」这一部分；固定头是白送的。")
    print()

    print("=" * 72)
    print("③ 用 MockEngine 跑一遍（假引擎，秒出，验证整条链路）")
    print("=" * 72)
    engine = MockEngine()
    results = engine.generate(grouped, SCHEMA)
    for row, res in zip(ROWS, results):
        print(f"  {row['product']:<6} {row['review'][:12]:<14} -> "
              f"{res.data['sentiment']:<8} {res.data['complaints']}"
              f"  cached={res.cached_tokens} new={res.new_tokens}")
    print()
    print(f"  成功 {sum(r.ok for r in results)}/{len(results)} 条；"
          f"总新算 token {sum(r.new_tokens for r in results)}")


if __name__ == "__main__":
    main()
