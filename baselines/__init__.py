"""baselines 包：占位实现，仅用于在队友交付前打通链路。

⚠️ 这些不是 B / C 的交付物，正式实验必须替换成他们的模块。
"""

from baselines.reorder_baseline import sort_by_context
from baselines.router_baseline import keyword_router

__all__ = ["sort_by_context", "keyword_router"]
