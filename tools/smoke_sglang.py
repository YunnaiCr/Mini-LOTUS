"""对真实 SGLang 服务做冒烟测试（需要服务已在 base_url 上运行）。

    python tools/smoke_sglang.py [base_url]
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from engine.client import SGLangClient, SGLangConfig  # noqa: E402
from interfaces import PromptSpec  # noqa: E402
from ops.prompts import build_prompts  # noqa: E402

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
    {"category": "数码", "product": "A耳机", "review": "物流太慢了，等了一周"},
    {"category": "数码", "product": "A耳机", "review": "音质还行，就是续航虚标"},
    {"category": "数码", "product": "B键盘", "review": "手感不错，键帽有个毛刺"},
    {"category": "数码", "product": "B键盘", "review": "价格贵了点，其他都好"},
    {"category": "家居", "product": "C牙刷", "review": "用了两周刷头就松了"},
    {"category": "家居", "product": "C牙刷", "review": "续航挺好，充电口盖容易掉"},
]


def main() -> int:
    base_url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:30000"
    client = SGLangClient(SGLangConfig(base_url=base_url, max_new_tokens=48))

    print(f"[1] health: {client.health()}")
    if not client.health():
        print("    服务不可用，先启动 start_server.sh")
        return 1

    client.flush_cache()
    prompts = build_prompts(ROWS, SPEC)
    print(f"[2] 发送 {len(prompts)} 条请求（并发 4，guided decoding 开启）")
    results = client.generate(prompts, SCHEMA, concurrency=4)

    print(f"[3] 结果：成功 {sum(r.ok for r in results)}/{len(results)}")
    for row, res in zip(ROWS, results):
        if res.ok:
            complaints = ",".join(res.data["complaints"]) or "-"
            print(
                f"    {row['product']:<6} {row['review'][:14]:<16} -> "
                f"{res.data['sentiment']:<8} {complaints:<20} "
                f"prompt={res.prompt_tokens:>4} cached={res.cached_tokens:>4} "
                f"new={res.new_tokens:>4} {res.e2e_ms:>7.0f}ms"
            )
        else:
            print(f"    {row['product']:<6} 失败: {res.error}")

    total_prompt = sum(r.prompt_tokens for r in results)
    total_cached = sum(r.cached_tokens for r in results)
    if total_prompt:
        print(
            f"[4] 合计 prompt={total_prompt} cached={total_cached} "
            f"new={total_prompt - total_cached} 命中率={total_cached / total_prompt:.1%}"
        )
    return 0 if all(r.ok for r in results) else 2


if __name__ == "__main__":
    sys.exit(main())
