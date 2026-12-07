"""碎片化率分母的回归测试。

背景：早期实现用 ``denom = anchor + frag``，在星型表上会虚高（实测 71% vs 真实 0.04%）。
本测试锁定两点：
  1. 星型/层级表：碎片化率必须很低
  2. 多维交叉表（论文 Fig.1b 形态）：碎片化率必须很高
"""

from __future__ import annotations

import unittest

from ggr.stats import detect_multi_dim_overlap


def star_rows(n_products: int = 20, per_product: int = 5) -> list[dict]:
    """类目 → 商品 严格嵌套；商品描述很长且只在同商品内重复。"""
    rows = []
    for i in range(n_products):
        info = f"商品{i}的详细描述：" + "做工扎实，参数稳定，适配良好。" * 12
        for j in range(per_product):
            rows.append({
                "main_category": "数码" if i % 2 == 0 else "家居",
                "store": f"店铺{i}",
                "product_info": info,
                "review_text": f"第{j}条评论",
            })
    return rows


def fig1b_rows() -> list[dict]:
    """三列各有各的连续块，且互相错开（论文 Fig.1b）。"""
    rows = []
    for i in range(3):
        rows.append({"来源": "官方文档", "问题类型": f"话题{i}", "语言": f"语言{i}"})
    for i in range(3):
        rows.append({"来源": f"博客{i}", "问题类型": "安装问题", "语言": f"语言{i}"})
    for i in range(3):
        rows.append({"来源": f"博客{i}", "问题类型": f"话题{i}", "语言": "Python"})
    return rows


class TestFragmentationDenominator(unittest.TestCase):
    def test_star_schema_is_low(self):
        rows = star_rows()
        report = detect_multi_dim_overlap(
            rows, ["main_category", "store", "product_info", "review_text"]
        )
        self.assertLess(
            report.fragmentation_ratio, 0.05,
            f"星型表碎片化率应接近 0，实际 {report.fragmentation_ratio:.1%}",
        )
        self.assertFalse(report.should_enable)

    def test_cross_schema_is_high(self):
        rows = fig1b_rows()
        report = detect_multi_dim_overlap(rows, ["来源", "问题类型", "语言"])
        self.assertGreater(
            report.fragmentation_ratio, 0.3,
            f"交叉表碎片化率应显著偏高，实际 {report.fragmentation_ratio:.1%}",
        )
        self.assertTrue(report.should_enable)

    def test_ratio_is_bounded(self):
        for rows, cols in ((star_rows(), ["main_category", "store", "product_info", "review_text"]),
                           (fig1b_rows(), ["来源", "问题类型", "语言"])):
            r = detect_multi_dim_overlap(rows, cols)
            self.assertGreaterEqual(r.fragmentation_ratio, 0.0)
            self.assertLessEqual(r.fragmentation_ratio, 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
