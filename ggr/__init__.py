"""成员 B：数据重排优化算法模块（GGR, MLSys 2025）。

常用导入::

    from ggr import ggr_reorder, ggr_reorder_auto, ggr_reorder_full, make_ggr_reorderer
    from ggr import (
        analyze_table,
        detect_multi_dim_overlap,
        discover_fd_rules,
        recommend_column_order,
        compute_phc,
    )
"""

from __future__ import annotations

from ggr.reorder import (
    compute_phc,
    ggr_reorder,
    ggr_reorder_auto,
    ggr_reorder_full,
    make_ggr_reorderer,
)
from ggr.stats import (
    ColumnStats,
    OverlapReport,
    analyze_table,
    detect_multi_dim_overlap,
    discover_fd_rules,
    expand_fd_rules,
    recommend_column_order,
)

__all__ = [
    "ColumnStats",
    "OverlapReport",
    "analyze_table",
    "compute_phc",
    "detect_multi_dim_overlap",
    "discover_fd_rules",
    "expand_fd_rules",
    "ggr_reorder",
    "ggr_reorder_auto",
    "ggr_reorder_full",
    "make_ggr_reorderer",
    "recommend_column_order",
]
