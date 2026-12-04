# mini-lotus

面向非结构化大数据的语义查询引擎（课程项目 A 部分：系统架构与推理引擎底座）。

> 设计参考：LOTUS 的语义算子（VLDB 2024）、GGR 的请求重排（MLSys 2025）、
> LOTUS 的级联优化与准确率保证（PVLDB 2025）；推理后端为 SGLang（RadixAttention）。

## 现状

| 模块 | 状态 | 说明 |
| :-- | :-- | :-- |
| `interfaces.py` | ✅ | 接口契约：`PromptSpec` / `ReorderPlan` / `RouteResult` / `Engine` 协议 |
| `ops/prompts.py` | ✅ | 三段式模板拼装 + 前缀复用统计 |
| `engine/mock.py` | ✅ | MockEngine，无 GPU 可跑，输出确定 |
| `engine/validate.py` | ✅ | 轻量 JSON Schema 校验 |
| `engine/client.py` | ⬜ | SGLang 异步客户端（下一步） |
| `ops/sem_filter.py` | ⬜ | 行级语义过滤 |
| `ops/sem_agg.py` | ⬜ | 组级语义聚合 |
| `engine/metrics.py` | ⬜ | 指标打点（TTFT / cached_tokens / 吞吐） |

## 快速开始

无需 GPU、无需第三方依赖（只用标准库）：

```bash
python -m unittest discover -s tests -t . -v   # 13 个用例
python demo.py                                  # 看一条 prompt + 行序对前缀的影响
```

## 结构

```
mini-lotus/
├── interfaces.py      # 团队契约：A 提供什么、B/C 要实现什么
├── ops/
│   └── prompts.py     # 三段式模板：固定头 / 上下文 / 变量
├── engine/
│   ├── mock.py        # MockEngine（确定性假引擎）
│   └── validate.py    # JSON Schema 校验
├── tests/
│   └── test_minimal.py
└── demo.py
```

## 接口约定（给 B / C / D）

```python
# B（GGR）实现这个协议：只输出"调度"，不碰 prompt 文本
def __call__(rows, cols, fd_rules=None) -> ReorderPlan

# C（级联）实现这个协议：只输出"哪些行不用问大模型"
def __call__(rows, query, threshold) -> RouteResult
```

- `ReorderPlan.row_order`：行顺序（0-based）；`field_order` 为 Q4 预留位，第一阶段传 `None`
- `RouteResult.confident_mask` / `values` / `rest_idx`：与行等长，`rest_idx` 为需复核的行号
- 三方只交换「行数据（Mapping）+ 索引（int）」，**不交换 prompt 文本**

## 设计要点

1. **固定头必须逐字节一致**：`PromptSpec.head` 里不能放时间戳、请求 ID 等逐请求变化的内容，
   否则前缀缓存全部失效（GGR 论文式 (2) 的直接推论）。
2. **变量放最后**：高基数列（评论正文）排在模板末尾，公共部分才能形成可复用前缀。
3. **字段顺序可逐行覆盖**：`build_prompt(..., field_order=...)`，为论文的逐行字段重排预留。
4. **Mock 与真实引擎同签名**：队友无卡也能开发，单测不依赖网络。

## 下一步

1. `engine/client.py`：SGLang 异步客户端（`/generate` + `meta_info.cached_tokens`）
2. `ops/sem_filter.py` / `ops/sem_agg.py`
3. `engine/metrics.py`：输出双层指标（`new_tokens` + 墙钟）
4. 接入 B / C 的 stub，跑通 Exp1–4

## 同步到 GPU 机器（服务器无 GitHub 访问）

GB10_3 的 IPv4 出站被限制，GitHub 只有 IPv4 地址，**远端直接 git pull 会超时**。
因此采用 git bundle：把仓库（含全部历史）打成单文件传过去，服务器上不落任何凭据。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\sync_remote.ps1
# 或指定机器
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\sync_remote.ps1 -Remote GB10_1
```

流程：本地 git bundle create --all → scp → 远端首次 clone、之后 etch + merge --ff-only。
GitHub 只用于多人协作与备份，推送始终在本地 Windows 完成。
