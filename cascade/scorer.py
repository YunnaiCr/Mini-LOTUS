"""代理模型打分器（Proxy Scorers）——为每行数据产出 ``[0, 1]`` 概率分数。

设计原则
--------
1. **统一协议**：所有代理模型实现 :class:`ProxyScorer`，输入 ``(texts, query)``，
   输出与 ``texts`` 等长的浮点概率列表 ``list[float]``，值域 ``[0.0, 1.0]``，
   表示满足 ``query``（即 ``match=True``）的置信度。
2. **延迟导入（Lazy Import）**：``torch`` / ``transformers`` / ``sentence_transformers``
   仅在实例化真实 GPU 打分器时导入，确保无卡环境下 ``import cascade`` 和单元测试零依赖运行。
3. **批处理 + 显存友好**：针对单卡 8GB 显存（如 RTX 4070 Laptop）默认启用 FP16、
   ``torch.inference_mode()`` 与可配置 ``batch_size``，最大化代理模型吞吐，降低端到端 ``wall_s``。

内置打分器
----------
* :class:`RerankerScorer`（**主力推荐**）：多语言 Cross-Encoder（默认 ``BAAI/bge-reranker-v2-m3``），
  原生支持“中文谓词 + 英文评论”跨语言匹配，FP16 仅占用 ~1.1GB 显存。
* :class:`SmallLLMScorer`（**LOTUS 原版范式**）：轻量小参数 LLM（如 ``Qwen2.5-1.5B-Instruct``），
  基于首 token 对数概率 ``P(Yes) / (P(Yes) + P(No))`` 输出精确校准概率；支持本地 HF 与远程 SGLang 双后端。
* :class:`EmbeddingScorer`（**消融对比**）：双塔多语言 Embedding（如 ``BAAI/bge-m3``），
  通过正/负锚点余弦相似度对比打分，用于报告中的模型选型消融对比。
* :class:`MockScorer`（**离线开发/单测**）：零依赖确定性打分器，支持离线跑通全链路与单元测试。
"""

from __future__ import annotations

import hashlib
import json
import math
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

__all__ = [
    "ProxyScorer",
    "extract_text",
    "MockScorer",
    "RerankerScorer",
    "SmallLLMScorer",
    "EmbeddingScorer",
]

_FALLBACK_TEXT_COLS = ("review_text", "review", "text", "content", "body")


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def extract_text(
    row: Mapping[str, Any],
    *,
    text_col: str = "review_text",
    context_cols: Sequence[str] = (),
    fallback_cols: Sequence[str] = _FALLBACK_TEXT_COLS,
) -> str:
    """从一行字典中安全提取用于代理模型打分的文本（不修改 ``row``）。

    若 ``text_col`` 不存在，依次在 ``fallback_cols`` 中兜底查找；若指定了
    ``context_cols``，则以简洁的键值对前缀拼接在正文之前。
    """
    body = ""
    if text_col in row and row[text_col] is not None:
        body = str(row[text_col]).strip()
    else:
        for c in fallback_cols:
            if c in row and row[c] is not None:
                body = str(row[c]).strip()
                break

    if not context_cols:
        return body

    ctx_parts = [
        f"{c}: {row[c]}"
        for c in context_cols
        if c in row and row[c] is not None and str(row[c]).strip()
    ]
    if not ctx_parts:
        return body
    return " | ".join(ctx_parts) + "\n" + body


class ProxyScorer(Protocol):
    """代理模型打分协议。"""

    name: str

    def score(self, texts: Sequence[str], query: str) -> list[float]:
        """对一批文本按 ``query`` 打分，返回与 ``texts`` 等长且在 ``[0, 1]`` 内的概率。"""
        ...


# --------------------------------------------------------------------------- #
# 1. 离线 Mock 打分器（零第三方依赖，用于单测与无卡联调）
# --------------------------------------------------------------------------- #
class MockScorer:
    """轻量词典 + 确定性噪声打分器，用于离线单测与流程验证。

    特点：
    * 纯 Python 标准库实现，结果完全确定（可复现）。
    * 能区分明显正/负样本与中间模糊样本，便于在无 GPU 环境下测试双阈值校准与权衡曲线。
    """

    name = "mock-scorer"

    _STRONG_POS_MATCH = (
        "terrible", "awful", "horrible", "garbage", "trash", "worst", "broken",
        "defective", "unplayable", "refund", "returned", "waste of money",
        "disappointed", "useless", "scam", "damaged", "stopped working",
        "太慢", "质量差", "垃圾", "退货", "失望", "很差", "损坏", "松动", "毛刺",
    )
    _MILD_POS_MATCH = (
        "slow", "issue", "problem", "bug", "crash", "lag", "poor", "cheap",
        "annoying", "not great", "overpriced", "missing", "delay", "scratch",
        "一般", "偏贵", "有点慢", "小问题", "虚标", "瑕疵",
    )
    _STRONG_NEG_MATCH = (
        "excellent", "amazing", "fantastic", "perfect", "masterpiece", "love it",
        "highly recommend", "best game", "works great", "awesome", "flawless",
        "super fun", "worth every penny", "very happy", "great product",
        "非常满意", "强烈推荐", "很好", "不错", "完美", "好评", "超赞", "流畅",
    )
    _MILD_NEG_MATCH = (
        "good", "nice", "fun", "enjoy", "solid", "decent", "works well", "happy",
        "fine", "like it", "fast", "clean", "smooth",
        "还行", "满意", "挺好", "好用", "可以",
    )

    def __init__(self, temperature: float = 1.0, jitter: float = 0.04) -> None:
        self.temperature = max(temperature, 1e-3)
        self.jitter = max(jitter, 0.0)

    def _score_one(self, text: str, query: str) -> float:
        low = text.lower()
        pos_hits = sum(2.0 for w in self._STRONG_POS_MATCH if w in low) + sum(
            0.8 for w in self._MILD_POS_MATCH if w in low
        )
        neg_hits = sum(2.0 for w in self._STRONG_NEG_MATCH if w in low) + sum(
            0.8 for w in self._MILD_NEG_MATCH if w in low
        )
        # 若 query 明确提到物流/shipping，给物流词额外权重以适配多谓词场景
        q_low = query.lower()
        if "物流" in q_low or "shipping" in q_low or "delivery" in q_low:
            if any(w in low for w in ("物流", "快递", "shipping", "delivery", "arrived late", "delayed")):
                pos_hits += 1.5
            else:
                neg_hits += 1.0

        logit = (pos_hits - neg_hits) / self.temperature
        if self.jitter > 0:
            digest = hashlib.md5(f"{query}::{text}".encode("utf-8")).digest()
            unit = (digest[0] / 255.0) * 2.0 - 1.0  # [-1, 1]
            logit += unit * self.jitter * 4.0
        return _sigmoid(logit)

    def score(self, texts: Sequence[str], query: str) -> list[float]:
        return [self._score_one(t, query) for t in texts]


# --------------------------------------------------------------------------- #
# 2. 主力推荐：多语言 Cross-Encoder Reranker（BAAI/bge-reranker-v2-m3）
# --------------------------------------------------------------------------- #
class RerankerScorer:
    """基于 HuggingFace Cross-Encoder 的代理打分器（默认 ``BAAI/bge-reranker-v2-m3``）。

    为什么作为首选主力：
    * 原生支持 100+ 语言，完美适配“中文谓词 + 英文 Amazon 评论”的跨语言场景；
    * FP16 显存占用约 1.1 GB，在 RTX 4070 (8GB) 上可大 batch 极速推理；
    * 直接对 ``(query, text)`` 做全注意力交互，对否定、转折与局部抱怨的识别远优于双塔 Embedding。

    可选参数 ``temperature`` 与 ``bias`` 用于 Platt Scaling 概率校准：
    ``p = sigmoid((logit + bias) / temperature)``。
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        *,
        device: str | None = None,
        batch_size: int = 32,
        max_length: int = 512,
        use_fp16: bool = True,
        temperature: float = 1.0,
        bias: float = 0.0,
        local_files_only: bool = False,
    ) -> None:
        self.model_name = model_name
        self.name = f"reranker:{model_name}"
        self.batch_size = max(1, batch_size)
        self.max_length = max_length
        self.temperature = max(temperature, 1e-4)
        self.bias = bias
        self.local_files_only = local_files_only

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "使用 RerankerScorer 需要安装 torch 与 transformers，"
                "请运行: pip install -r requirements-cascade.txt"
            ) from exc

        self._torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.use_fp16 = bool(use_fp16 and device.startswith("cuda"))

        self._tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        dtype = torch.float16 if self.use_fp16 else torch.float32
        self._model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            torch_dtype=dtype,
            local_files_only=local_files_only,
        )
        self._model.to(self.device)
        self._model.eval()

    def score_logits(self, texts: Sequence[str], query: str) -> list[float]:
        """返回未过 Sigmoid 的原始 logits，便于外部做 Platt Scaling 校准。"""
        if not texts:
            return []
        torch = self._torch
        logits_all: list[float] = []

        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch_texts = list(texts[start : start + self.batch_size])
                pairs = [[query, t] for t in batch_texts]
                inputs = self._tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outputs = self._model(**inputs, return_dict=True)
                scores = outputs.logits.view(-1).float().cpu().tolist()
                logits_all.extend(float(s) for s in scores)
        return logits_all

    def score(self, texts: Sequence[str], query: str) -> list[float]:
        logits = self.score_logits(texts, query)
        return [_sigmoid((x + self.bias) / self.temperature) for x in logits]


# --------------------------------------------------------------------------- #
# 3. LOTUS 原版范式：小参数 LLM + Logprobs（支持本地 HF 与远程 SGLang 双后端）
# --------------------------------------------------------------------------- #
class SmallLLMScorer:
    """轻量小参数 LLM 代理打分器（如 ``Qwen2.5-1.5B-Instruct`` / ``0.5B``）。

    核心原理（PVLDB 2025 LOTUS）：
    让小模型仅做单步前向（无需自回归解码整段 JSON），直接提取下一 token
    在正/负答案 token（``Yes`` vs ``No``）上的对数概率，计算归一化概率：

        p = exp(logP(Yes)) / (exp(logP(Yes)) + exp(logP(No)))

    支持两种运行后端：
    * ``backend="hf"``：本地 PyTorch + Transformers（RTX 4070 8GB 跑 1.5B FP16 约占 3.2GB 显存）。
    * ``backend="sglang"``：调用 SGLang 服务的 ``/generate``（``return_logprob=True``），
      适合在多卡/GPU 服务器上起轻量模型服务，客户端零额外依赖。
    """

    DEFAULT_TEMPLATE = (
        "You are a binary classifier. Determine whether the following text satisfies the condition.\n"
        "Condition: {query}\n"
        "Text: {text}\n"
        "Does the text satisfy the condition? Answer with a single word, Yes or No.\n"
        "Answer:"
    )

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        *,
        backend: str = "hf",
        base_url: str = "http://127.0.0.1:30001",
        device: str | None = None,
        batch_size: int = 16,
        max_length: int = 512,
        use_fp16: bool = True,
        prompt_template: str | None = None,
        timeout_s: float = 60.0,
        local_files_only: bool = False,
        top_logprobs_num: int = 50,
        tokenizer_path: str | None = None,
    ) -> None:
        if backend not in ("hf", "sglang"):
            raise ValueError("backend 只能是 'hf' 或 'sglang'")
        self.model_name = model_name
        self.backend = backend
        self.base_url = base_url.rstrip("/")
        self.name = f"small-llm({backend}):{model_name}"
        self.batch_size = max(1, batch_size)
        self.max_length = max_length
        self.prompt_template = prompt_template or self.DEFAULT_TEMPLATE
        self.timeout_s = timeout_s
        self.top_logprobs_num = max(1, int(top_logprobs_num))
        # SGLang 的 top_logprobs 条目里 token_text 常为 null，只能按 token id 匹配；
        # 传入 tokenizer.json 时预先解析出 Yes/No 的 id 集合。
        self._yes_tok_ids: set[int] = set()
        self._no_tok_ids: set[int] = set()
        if tokenizer_path:
            self._load_token_ids(tokenizer_path)

        if backend == "hf":
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise ImportError(
                    "使用 SmallLLMScorer(backend='hf') 需要安装 torch 与 transformers，"
                    "请运行: pip install -r requirements-cascade.txt"
                ) from exc

            self._torch = torch
            if device is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self.device = device
            self.use_fp16 = bool(use_fp16 and device.startswith("cuda"))

            self._tokenizer = AutoTokenizer.from_pretrained(
                model_name, local_files_only=local_files_only
            )
            self._tokenizer.padding_side = "left"
            if self._tokenizer.pad_token_id is None:
                self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

            dtype = torch.float16 if self.use_fp16 else torch.float32
            self._model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=dtype,
                local_files_only=local_files_only,
            )
            self._model.to(self.device)
            self._model.eval()

            self._yes_ids = self._collect_token_ids(("Yes", " Yes", "yes", "True", " true", "是"))
            self._no_ids = self._collect_token_ids(("No", " No", "no", "False", " false", "否"))
            if not self._yes_ids or not self._no_ids:
                raise RuntimeError("未能从 tokenizer 中解析出 Yes/No token id")
            self._use_chat_template = bool(
                prompt_template is None
                and getattr(self._tokenizer, "chat_template", None)
            )

    def _load_token_ids(self, tokenizer_path: str) -> None:
        """从 tokenizer.json 的 vocab 中解析 Yes/No 的 token id。"""
        try:
            vocab = json.loads(Path(tokenizer_path).read_text(encoding="utf-8"))["model"]["vocab"]
        except Exception:  # noqa: BLE001
            return
        yes_words = ("Yes", " Yes", "yes", " yes", "YES", " YES", "True", " true", "是")
        no_words = ("No", " No", "no", " no", "NO", " NO", "False", " false", "否")
        self._yes_tok_ids = {int(vocab[w]) for w in yes_words if w in vocab}
        self._no_tok_ids = {int(vocab[w]) for w in no_words if w in vocab}

    def _collect_token_ids(self, candidates: Sequence[str]) -> list[int]:
        ids: list[int] = []
        for token in candidates:
            encoded = self._tokenizer.encode(token, add_special_tokens=False)
            if len(encoded) == 1 and encoded[0] not in ids:
                ids.append(encoded[0])
        return ids

    def _format_prompt(self, text: str, query: str) -> str:
        # 截断过长正文，防止把 query/指令顶出上下文
        clipped = text[:2000]
        if getattr(self, "_use_chat_template", False):
            messages = [
                {
                    "role": "system",
                    "content": (
                        "你是精准的数据分析二分类助手。"
                        "判断给定文本是否满足用户的判断条件，只回答 Yes 或 No，不要输出其他任何内容。"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"判断条件：{query}\n"
                        f"待判断文本：{clipped}\n"
                        "该文本是否满足上述判断条件？请只回答 Yes 或 No。"
                    ),
                },
            ]
            return str(
                self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        return self.prompt_template.format(query=query, text=clipped)

    def _score_hf(self, texts: Sequence[str], query: str) -> list[float]:
        torch = self._torch
        probs: list[float] = []
        yes_idx = torch.tensor(self._yes_ids, device=self.device, dtype=torch.long)
        no_idx = torch.tensor(self._no_ids, device=self.device, dtype=torch.long)

        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch_prompts = [
                    self._format_prompt(t, query)
                    for t in texts[start : start + self.batch_size]
                ]
                inputs = self._tokenizer(
                    batch_prompts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                logits = self._model(**inputs).logits[:, -1, :].float()
                log_probs = torch.log_softmax(logits, dim=-1)
                yes_lp = torch.logsumexp(log_probs[:, yes_idx], dim=-1)
                no_lp = torch.logsumexp(log_probs[:, no_idx], dim=-1)
                batch_p = torch.sigmoid(yes_lp - no_lp).cpu().tolist()
                probs.extend(float(p) for p in batch_p)
        return probs

    def _score_sglang_one(self, prompt: str) -> float:
        payload = {
            "text": prompt,
            "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
            "return_logprob": True,
            "top_logprobs_num": self.top_logprobs_num,
        }
        req = urllib.request.Request(
            f"{self.base_url}/generate",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
        if isinstance(parsed, list):
            parsed = parsed[0]
        meta = parsed.get("meta_info") or {}
        top_lps = meta.get("output_top_logprobs") or []
        if top_lps and isinstance(top_lps[0], list):
            # 优先按 token id 匹配（SGLang 的 token_text 常为 null）
            if self._yes_tok_ids and self._no_tok_ids:
                p_yes = p_no = 0.0
                for item in top_lps[0]:
                    if not isinstance(item, (list, tuple)) or len(item) < 2:
                        continue
                    lp, tid = float(item[0]), int(item[1])
                    if tid in self._yes_tok_ids:
                        p_yes += math.exp(lp)
                    elif tid in self._no_tok_ids:
                        p_no += math.exp(lp)
                if p_yes + p_no > 0:
                    return p_yes / (p_yes + p_no)
                return 0.5

            yes_lps: list[float] = []
            no_lps: list[float] = []
            for item in top_lps[0]:
                # 兼容 [logprob, token_id, token_text] 且 text 非空的后端
                if len(item) >= 3 and item[2] is not None:
                    lp, tok_text = float(item[0]), str(item[2]).strip().lower()
                    if tok_text in ("yes", "true", "是"):
                        yes_lps.append(lp)
                    elif tok_text in ("no", "false", "否"):
                        no_lps.append(lp)
            if yes_lps and no_lps:
                return _sigmoid(max(yes_lps) - max(no_lps))
            if yes_lps:
                return min(0.99, math.exp(max(yes_lps)))
            if no_lps:
                return max(0.01, 1.0 - math.exp(max(no_lps)))
        text = str(parsed.get("text") or "").strip().lower()
        if text.startswith(("yes", "true", "是")):
            return 0.75
        if text.startswith(("no", "false", "否")):
            return 0.25
        return 0.5

    def _score_sglang(self, texts: Sequence[str], query: str) -> list[float]:
        from concurrent.futures import ThreadPoolExecutor

        prompts = [self._format_prompt(t, query) for t in texts]
        workers = max(1, min(self.batch_size, len(prompts)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(self._score_sglang_one, prompts))

    def score(self, texts: Sequence[str], query: str) -> list[float]:
        if not texts:
            return []
        if self.backend == "hf":
            return self._score_hf(texts, query)
        return self._score_sglang(texts, query)


# --------------------------------------------------------------------------- #
# 4. 消融对比：双塔 Embedding 打分器（BAAI/bge-m3）
# --------------------------------------------------------------------------- #
class EmbeddingScorer:
    """基于 SentenceTransformers 双塔 Embedding 的对比打分器（默认 ``BAAI/bge-m3``）。

    通过对比文本与“肯定假设 / 否定假设”两个锚点句的余弦相似度差值来计算概率：
    ``p = sigmoid((cos(text, pos_anchor) - cos(text, neg_anchor)) / temperature)``。
    适合用于报告中与 Cross-Encoder / 小 LLM 做消融对比。
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        *,
        device: str | None = None,
        batch_size: int = 64,
        temperature: float = 0.08,
        positive_prefix: str = "满足以下条件：",
        negative_prefix: str = "不满足以下条件，完全相反：",
    ) -> None:
        self.model_name = model_name
        self.name = f"embedding:{model_name}"
        self.batch_size = max(1, batch_size)
        self.temperature = max(temperature, 1e-4)
        self.positive_prefix = positive_prefix
        self.negative_prefix = negative_prefix

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "使用 EmbeddingScorer 需要安装 sentence-transformers，"
                "请运行: pip install sentence-transformers"
            ) from exc

        self._model = SentenceTransformer(model_name, device=device)

    def score(self, texts: Sequence[str], query: str) -> list[float]:
        if not texts:
            return []
        pos_anchor = f"{self.positive_prefix}{query}"
        neg_anchor = f"{self.negative_prefix}{query}"
        anchor_embs = self._model.encode(
            [pos_anchor, neg_anchor],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        text_embs = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        pos_sims = text_embs @ anchor_embs[0]
        neg_sims = text_embs @ anchor_embs[1]
        diffs = (pos_sims - neg_sims) / self.temperature
        return [_sigmoid(float(d)) for d in diffs]
