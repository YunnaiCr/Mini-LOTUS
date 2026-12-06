# `ggr/` — 数据重排优化模块（成员 B）

参考论文：*Optimizing LLM Queries in Relational Data Analytics Workloads*（Shu Liu et al., UC Berkeley, **MLSys 2025**, `arXiv:2403.05821v2`）。

---

## 1. 接口与使用方式

严格遵循 [interfaces.py](../interfaces.py) 中的 `Reorderer` 协议，仅交换「行数据 + 索引」，不修改入参 `rows`，不拼装 Prompt 文本：

```python
from ggr import ggr_reorder, ggr_reorder_auto, ggr_reorder_full, make_ggr_reorderer

# ① 阶段一默认模式（field_order=None，遵守 docs/接口说明.md 阶段一约定）
plan = ggr_reorder(rows, cols, fd_rules)

# ② 自适应模式（推荐用于第三周扩展）：自动检测多维重叠 + PHC 防劣化闸门
plan = ggr_reorder_auto(rows, cols, fd_rules)

# ③ 强制全开模式（专用于论文消融对比，默认 max_row_depth=4, max_col_depth=2）
plan = ggr_reorder_full(rows, cols, fd_rules)

# ④ 接入 sem_filter（A 侧一行代码都不用改）
sem_filter(df, "review_text", predicate, use_ggr=True, reorderer=ggr_reorder)
```

---

## 2. 适用条件与“何时不该开 `field_order`”

### 2.1 适用边界（实事求是）

| 表结构类型 | 典型样例 | `GGR-Fixed` vs 朴素排序 `sort_by_context` | 是否应开启逐行 `field_order` |
| :--- | :--- | :--- | :--- |
| **星型 / 单一层级 FD 宽表**（模板已按低基数在前排好） | 电商评论 Join 商品表（如 Amazon Video_Games：`main_category <- store <- parent_asin`） | **理论 PHC 完全等价（无增量收益）**；两者均大幅优于原始乱序 | **不应开启**（强制开启反而可能因按商品热度剥离打断跨商品的父类目/店铺边界，导致 PHC 略低 1%–2%） |
| **默认列序欠佳的宽表** | 高基数列（如 `review_text` / `timestamp`）误排在模板前面（论文 Sec 6.2） | 需先用 `recommend_column_order` 调整 `context_cols`，或通过 `GGR-Auto` 自动纠偏 | **可由 `GGR-Auto` 自动纠偏** |
| **多维部分重叠宽表（论文 Fig. 1b）** | RAG 多证据上下文（`ctx_1..ctx_k, question`）、多实体非层级交叉表 | 任何固定列序最多只能吃满 1 个维度的共享块，存在理论天花板 | **强烈建议开启**（逐行动态列重排可带来最高 $m\times$ 的 PHC 跃升） |

### 2.2 何时不该开 `field_order`
1. **星型 / 层级 FD 结构宽表**：通过 `detect_multi_dim_overlap(rows, cols, fd_rules)` 检测，跨列碎片化打散率接近 0（默认阈值 `< 15%`），此时固定列序已经捕获了完整层级前缀，开 `field_order` 既无收益又可能引入跨商品边界切换损失。
2. **动态列序相对固定列序无显著增益**：在 `field_order_mode="auto"`（即 `ggr_reorder_auto`）下，算法会先用 `detect_multi_dim_overlap` 预判，再用 `compute_phc` 对拍，**仅当动态列序相对固定列序带来 $\ge 2\%$ 真实 PHC 增益时才输出 `field_order`**，否则自动回退为 `field_order=None`。
3. **小参数 LLM 对字段顺序高度敏感的任务**：论文 Section 6.4 指出，较小的模型（如 8B 及以下）在字段顺序变化时准确率可能出现波动，若任务对顺序敏感且收益有限，应保持 `field_order=None`。

---

## 3. 指标口径说明（切勿混比）

| 函数 / 类 | 所在位置 | 计算口径 | 是否含固定头 `head` | 用途 |
| :--- | :--- | :--- | :--- | :--- |
| `compute_phc` | `ggr/reorder.py` | 论文式 (1)–(2)：相邻请求单元格精确匹配，按长度**平方加权** $\sum \text{len}^2$ | **不含** | 算法内部优化目标（反映 Attention prefill $O(L^2)$ 计算量） |
| `PrefixStats` | `ops/prompts.py` | 完整 Prompt 逐字符最长公共前缀，**线性字符数**，输出 `hit_rate` (PHR) | **包含** | 工程侧近似 Token 缓存命中率评估 |

---

## 4. 离线评估与自测命令

```bash
# 运行 B 模块专项单测
python -m unittest tests.test_ggr -v

# 运行全仓库单元测试
python -m unittest discover -s tests -t . -v

# 运行内置双场景离线对比（含 PHC / PHR / 耗时 / 峰值内存）
python -m ggr.eval --limit 420

# 在真实宽表上运行统计分析与对比
python -m ggr.eval --data path/to/wide.parquet --limit 1000 \
    --cols main_category,store,categories,parent_asin,review_text --text-col review_text
```
