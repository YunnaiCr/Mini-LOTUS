"""置信度校准与双阈值搜索（参考 PVLDB 2025 LOTUS Model Cascade）。

核心功能
--------
1. :func:`evaluate_dual_threshold`：给定代理分数与真值（或大模型 Oracle 标签），
   精确计算任意双阈值 ``(tau_low, tau_high)`` 下的 F1、Accuracy、F1 损失与大模型调用比例。
2. :func:`calibrate_thresholds`：经验最优双阈值搜索——在满足目标 ``max_f1_drop`` /
   ``min_accuracy`` 约束的前提下，最小化大模型调用比例（``oracle_call_rate``）。
3. :func:`calibrate_lotus_hoeffding`：LOTUS 统计准确率保证校准——利用 Hoeffding
   上置信界（Upper Confidence Bound）在置信水平 ``1 - delta`` 下约束端到端错误率不超过
   ``alpha``，防止小样本校准过拟合。
4. :func:`sweep_tradeoff_curve`：扫描完整工作区间，产出 Pareto 最优的
   「大模型调用比例 vs. F1 / Accuracy」权衡曲线，用于实验报告绘图。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

__all__ = [
    "CalibrationConfig",
    "TradeoffPoint",
    "CalibrationResult",
    "CrossValSummary",
    "compute_binary_metrics",
    "evaluate_dual_threshold",
    "calibrate_thresholds",
    "calibrate_lotus_hoeffding",
    "cross_validate_calibration",
    "sweep_tradeoff_curve",
]


@dataclass(frozen=True)
class CalibrationConfig:
    """校准配置参数。"""

    max_f1_drop: float = 0.02
    min_accuracy: float | None = None
    max_error_rate: float = 0.02
    delta: float = 0.05
    grid_size: int = 41
    target_metric: str = "f1"  # "f1" 或 "accuracy"


@dataclass(frozen=True)
class TradeoffPoint:
    """权衡曲线上的单个工作点。"""

    tau_low: float
    tau_high: float
    oracle_call_rate: float
    llm_reduction_rate: float
    f1: float
    accuracy: float
    precision: float
    recall: float
    f1_drop: float
    accuracy_drop: float
    proxy_accuracy: float
    n_total: int
    n_proxy_pos: int
    n_proxy_neg: int
    n_oracle: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "tau_low": round(self.tau_low, 4),
            "tau_high": round(self.tau_high, 4),
            "oracle_call_rate": round(self.oracle_call_rate, 4),
            "llm_reduction_rate": round(self.llm_reduction_rate, 4),
            "f1": round(self.f1, 4),
            "accuracy": round(self.accuracy, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1_drop": round(self.f1_drop, 4),
            "accuracy_drop": round(self.accuracy_drop, 4),
            "proxy_accuracy": round(self.proxy_accuracy, 4),
            "n_total": self.n_total,
            "n_proxy_pos": self.n_proxy_pos,
            "n_proxy_neg": self.n_proxy_neg,
            "n_oracle": self.n_oracle,
        }


@dataclass(frozen=True)
class CalibrationResult:
    """校准结果：包含最优双阈值、预期指标与方法说明。"""

    method: str
    tau_low: float
    tau_high: float
    point: TradeoffPoint
    baseline_f1: float
    baseline_accuracy: float
    meta: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "tau_low": round(self.tau_low, 4),
            "tau_high": round(self.tau_high, 4),
            "baseline_f1": round(self.baseline_f1, 4),
            "baseline_accuracy": round(self.baseline_accuracy, 4),
            "point": self.point.to_dict(),
            "meta": dict(self.meta),
        }


def compute_binary_metrics(
    pred: Sequence[bool],
    truth: Sequence[bool],
) -> dict[str, float]:
    """计算二分类 Precision / Recall / F1 / Accuracy（与 ``run_experiments.py`` 口径一致）。"""
    if len(pred) != len(truth):
        raise ValueError(f"pred 长度 {len(pred)} != truth 长度 {len(truth)}")
    n = len(pred)
    if n == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0}
    tp = sum(1 for p, t in zip(pred, truth) if p and t)
    fp = sum(1 for p, t in zip(pred, truth) if p and not t)
    fn = sum(1 for p, t in zip(pred, truth) if not p and t)
    tn = n - tp - fp - fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / n
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def evaluate_dual_threshold(
    scores: Sequence[float],
    oracle_labels: Sequence[bool],
    tau_low: float,
    tau_high: float,
    *,
    ground_truth: Sequence[bool] | None = None,
) -> TradeoffPoint:
    """评估一组双阈值 ``(tau_low, tau_high)`` 的端到端级联表现。

    Args:
        scores: 代理模型输出的 ``[0, 1]`` 分数。
        oracle_labels: 大模型（Oracle）在每行上的布尔判定；若暂无大模型预测，可直接传人工真值。
        tau_low: 负样本高置信上界（``score <= tau_low`` 判 ``False``）。
        tau_high: 正样本高置信下界（``score >= tau_high`` 判 ``True``）。
        ground_truth: 可选人工真值；省略时以 ``oracle_labels`` 作为评估基准。
    """
    n = len(scores)
    if len(oracle_labels) != n:
        raise ValueError("scores 与 oracle_labels 长度不一致")
    truth = list(oracle_labels if ground_truth is None else ground_truth)
    if len(truth) != n:
        raise ValueError("ground_truth 与 scores 长度不一致")

    base = compute_binary_metrics([bool(v) for v in oracle_labels], [bool(v) for v in truth])

    pred: list[bool] = []
    n_pos = 0
    n_neg = 0
    n_oracle = 0
    proxy_correct = 0

    for s, oracle_y, true_y in zip(scores, oracle_labels, truth):
        sf = float(s)
        if sf >= tau_high:
            pred.append(True)
            n_pos += 1
            if bool(true_y) is True:
                proxy_correct += 1
        elif sf <= tau_low:
            pred.append(False)
            n_neg += 1
            if bool(true_y) is False:
                proxy_correct += 1
        else:
            pred.append(bool(oracle_y))
            n_oracle += 1

    m = compute_binary_metrics(pred, [bool(v) for v in truth])
    n_proxy = n_pos + n_neg
    oracle_rate = n_oracle / n if n else 0.0
    proxy_acc = proxy_correct / n_proxy if n_proxy else 1.0

    return TradeoffPoint(
        tau_low=max(0.0, min(1.0, float(tau_low))),
        tau_high=max(0.0, min(1.0, float(tau_high))),
        oracle_call_rate=oracle_rate,
        llm_reduction_rate=1.0 - oracle_rate,
        f1=m["f1"],
        accuracy=m["accuracy"],
        precision=m["precision"],
        recall=m["recall"],
        f1_drop=max(0.0, base["f1"] - m["f1"]),
        accuracy_drop=max(0.0, base["accuracy"] - m["accuracy"]),
        proxy_accuracy=proxy_acc,
        n_total=n,
        n_proxy_pos=n_pos,
        n_proxy_neg=n_neg,
        n_oracle=n_oracle,
    )


def _candidate_grid(scores: Sequence[float], grid_size: int) -> list[float]:
    """结合均匀网格与分数分位数构造候选阈值集合，保证稀疏/偏态分布都能精准切分。"""
    pts: set[float] = {0.0, 1.0}
    if grid_size >= 2:
        for k in range(grid_size):
            pts.add(round(k / (grid_size - 1), 6))
    if scores:
        ordered = sorted(float(s) for s in scores)
        n = len(ordered)
        steps = min(n, max(grid_size, 25))
        for k in range(steps):
            idx = int(round(k * (n - 1) / max(steps - 1, 1)))
            v = ordered[idx]
            pts.add(round(max(0.0, min(1.0, v)), 6))
    return sorted(pts)


def calibrate_thresholds(
    scores: Sequence[float],
    oracle_labels: Sequence[bool],
    *,
    ground_truth: Sequence[bool] | None = None,
    max_f1_drop: float = 0.02,
    min_accuracy: float | None = None,
    grid_size: int = 41,
    symmetric: bool = False,
) -> CalibrationResult:
    """在评测/校准集上搜索满足准确率约束且大模型调用率最低的双阈值 ``(tau_low, tau_high)``。

    Args:
        scores: 代理模型分数。
        oracle_labels: 大模型或评测集真值标签。
        ground_truth: 可选人工真值。
        max_f1_drop: 允许的最大 F1 损失（如 ``0.02`` 表示损失不超过 2%）。
        min_accuracy: 可选最低准确率下限（如 ``0.95``）。
        grid_size: 候选网格分辨率。
        symmetric: 为 True 时只搜索对称阈值 ``tau_low = 1 - tau_high``（用于消融对比）。
    """
    if not scores:
        raise ValueError("校准样本不能为空")
    truth = list(oracle_labels if ground_truth is None else ground_truth)
    base = compute_binary_metrics([bool(v) for v in oracle_labels], [bool(v) for v in truth])

    grid = _candidate_grid(scores, grid_size)
    # 始终包含全走大模型的保底解；注意阈值必须用哨兵 (-1, 2)，
    # 不能用 (0, 1)——后者会把分数恰好为 0/1 的行截断成高置信
    best_point = evaluate_dual_threshold(scores, oracle_labels, -1.0, 2.0, ground_truth=truth)
    best_pair = (-1.0, 2.0)

    pairs: list[tuple[float, float]] = []
    # 当分数自然分布在 0.5 两侧时，约束 tau_low <= 0.5 <= tau_high，防止小样本搜索过拟合
    has_both_sides = min(scores) < 0.5 < max(scores)
    if symmetric:
        for hi in grid:
            if hi >= 0.5:
                pairs.append((round(1.0 - hi, 6), hi))
    else:
        for lo in grid:
            if has_both_sides and lo > 0.5:
                continue
            for hi in grid:
                if has_both_sides and hi < 0.5:
                    continue
                if lo <= hi:
                    pairs.append((lo, hi))

    for lo, hi in pairs:
        pt = evaluate_dual_threshold(scores, oracle_labels, lo, hi, ground_truth=truth)
        if pt.f1_drop > max_f1_drop + 1e-12:
            continue
        if min_accuracy is not None and pt.accuracy + 1e-12 < min_accuracy:
            continue
        # 主目标：最小化大模型调用率；同等调用率下优先 F1 更高、Accuracy 更高
        if (
            pt.oracle_call_rate < best_point.oracle_call_rate - 1e-12
            or (
                abs(pt.oracle_call_rate - best_point.oracle_call_rate) <= 1e-12
                and (pt.f1, pt.accuracy) > (best_point.f1, best_point.accuracy)
            )
        ):
            best_point = pt
            best_pair = (lo, hi)

    return CalibrationResult(
        method="symmetric_grid" if symmetric else "empirical_dual_grid",
        tau_low=best_pair[0],
        tau_high=best_pair[1],
        point=best_point,
        baseline_f1=base["f1"],
        baseline_accuracy=base["accuracy"],
        meta={
            "max_f1_drop": max_f1_drop,
            "min_accuracy": min_accuracy,
            "n_samples": len(scores),
            "grid_size": grid_size,
        },
    )


def _hoeffding_upper_bound(errors: int, n_total: int, delta: float) -> float:
    """对总体错误率 ``e / N`` 构造 Hoeffding 上置信界（单侧显著性 ``delta``）。"""
    if n_total <= 0:
        return 1.0
    emp = errors / n_total
    radius = math.sqrt(math.log(1.0 / max(delta, 1e-12)) / (2.0 * n_total))
    return min(1.0, emp + radius)


def _binom_cdf(k: int, n: int, p: float) -> float:
    """纯标准库精确计算 ``P(Binomial(n, p) <= k)``（对数域防溢出）。"""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    if k >= n:
        return 1.0
    if k < 0:
        return 0.0
    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    lg_n1 = math.lgamma(n + 1)
    total = 0.0
    for i in range(k + 1):
        log_term = lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        total += math.exp(log_term)
    return min(1.0, total)


def _clopper_pearson_upper_bound(errors: int, n_total: int, delta: float) -> float:
    """精确有限样本二项上置信界（Clopper-Pearson UCB）。

    满足 ``P(Binomial(n_total, p_upper) <= errors) == delta``。
    当真实错误率很低（如 1%–5%）且样本量在 500–1000 时，比 Hoeffding 紧约 5–10 倍，
    同时保持严格的有限样本统计保证。
    """
    if n_total <= 0 or errors >= n_total:
        return 1.0
    delta = max(min(delta, 0.999999), 1e-12)
    if errors == 0:
        return 1.0 - (delta ** (1.0 / n_total))
    lo, hi = errors / n_total, 1.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if _binom_cdf(errors, n_total, mid) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def calibrate_lotus_hoeffding(
    scores: Sequence[float],
    oracle_labels: Sequence[bool],
    *,
    alpha: float = 0.05,
    delta: float = 0.05,
    grid_size: int = 51,
    bound: str = "clopper_pearson",
    bonferroni: bool = True,
) -> CalibrationResult:
    """LOTUS（PVLDB 2025）统计准确率保证双阈值校准。

    在置信水平 ``1 - delta`` 下，约束级联相对大模型（Oracle）的总体错误率不超过 ``alpha``：
        * 默认采用精确有限样本二项上置信界 ``bound="clopper_pearson"``（比 Hoeffding
          更紧致，在 500–1000 条评测集上即可在 ``alpha=0.02~0.05`` 下大幅削减调用）；
        * 也支持 ``bound="hoeffding"`` 做对比分析。

    重要（样本内偏差）
    ------------------
    本函数在**同一批样本**上先搜索阈值、再计算上界，因此这个上界**不是**对新数据的
    严格保证（存在选择偏差 / winner's curse），只能当作"样本内上置信界诊断"。
    另外网格搜索做了多次比较：默认用 Bonferroni 把 ``delta`` 摊到每个候选阈值
    （``delta / (2·len(grid))``），可用 ``bonferroni=False`` 关闭以便与朴素做法对比。

    若需要可对外报告的泛化上界，请使用 ``cross_validate_calibration(..., method="lotus")``：
    它在训练折上校准、在**留出的测试折**上计算 UCB。
    """
    if not scores:
        raise ValueError("校准样本不能为空")
    if bound not in ("clopper_pearson", "hoeffding"):
        raise ValueError("bound 只能是 'clopper_pearson' 或 'hoeffding'")
    n = len(scores)
    labels = [bool(v) for v in oracle_labels]
    if len(labels) != n:
        raise ValueError("scores 与 oracle_labels 长度不一致")

    ucb_fn = _clopper_pearson_upper_bound if bound == "clopper_pearson" else _hoeffding_upper_bound
    base = compute_binary_metrics(labels, labels)
    grid = _candidate_grid(scores, grid_size)

    # 正/负两端各分配 alpha/2 错误预算；显著性按候选数做 Bonferroni 校正
    half_alpha = alpha / 2.0
    n_tests = max(2 * len(grid), 1)
    half_delta = delta / n_tests if bonferroni else delta / 2.0

    best_hi: float | None = None
    for hi in grid:  # 从小到大扫，找到最小合法 tau_high（覆盖最多正样本）
        err_pos = sum(1 for s, y in zip(scores, labels) if float(s) >= hi and not y)
        if ucb_fn(err_pos, n, half_delta) <= half_alpha:
            best_hi = hi
            break

    best_lo: float | None = None
    hi_cap = 1.0 if best_hi is None else best_hi
    for lo in reversed(grid):  # 从大到小扫，找到最大合法 tau_low（覆盖最多负样本）
        if lo > hi_cap:
            continue
        err_neg = sum(1 for s, y in zip(scores, labels) if float(s) <= lo and y)
        if ucb_fn(err_neg, n, half_delta) <= half_alpha:
            best_lo = lo
            break

    eff_lo = -1.0 if best_lo is None else best_lo
    eff_hi = 2.0 if best_hi is None else best_hi
    err_pos_final = sum(1 for s, y in zip(scores, labels) if float(s) >= eff_hi and not y)
    err_neg_final = sum(1 for s, y in zip(scores, labels) if float(s) <= eff_lo and y)
    ucb_total = ucb_fn(err_pos_final + err_neg_final, n, delta)

    if (best_lo is None and best_hi is None) or ucb_total > alpha:
        pt = evaluate_dual_threshold(scores, labels, -1.0, 2.0)
        tau_lo_out, tau_hi_out = 0.0, 1.0
        guaranteed = False
    else:
        pt = evaluate_dual_threshold(scores, labels, eff_lo, eff_hi)
        tau_lo_out = 0.0 if best_lo is None else best_lo
        tau_hi_out = 1.0 if best_hi is None else best_hi
        guaranteed = True

    return CalibrationResult(
        method=f"lotus_{bound}",
        tau_low=tau_lo_out,
        tau_high=tau_hi_out,
        point=pt,
        baseline_f1=base["f1"],
        baseline_accuracy=base["accuracy"],
        meta={
            "bound": bound,
            "alpha": alpha,
            "delta": delta,
            "bonferroni": bonferroni,
            "n_tests": 2 * len(grid),
            "n_samples": n,
            "error_rate_ucb": round(ucb_total, 4),
            "statistical_guarantee_met": guaranteed,
            "zero_error_ucb": round(ucb_fn(0, n, half_delta), 4),
        },
    )


def sweep_tradeoff_curve(
    scores: Sequence[float],
    oracle_labels: Sequence[bool],
    *,
    ground_truth: Sequence[bool] | None = None,
    grid_size: int = 31,
    symmetric: bool = False,
) -> list[TradeoffPoint]:
    """扫描阈值空间，返回「大模型调用率 vs. F1」的 Pareto 最优权衡曲线。

    返回的列表按 ``oracle_call_rate`` 升序排列（从全小模型 0% 到全大模型 100%），
    每个点都在相同或更低调用率下达到最优 F1，可直接用于论文/报告作图。
    """
    if not scores:
        return []
    truth = list(oracle_labels if ground_truth is None else ground_truth)
    grid = _candidate_grid(scores, grid_size)

    candidates: list[TradeoffPoint] = [
        # 显式包含“全大模型（100% 调用）”端点
        evaluate_dual_threshold(scores, oracle_labels, -1.0, 2.0, ground_truth=truth),
    ]
    if symmetric:
        for hi in grid:
            if hi >= 0.5:
                lo = round(1.0 - hi, 6)
                candidates.append(
                    evaluate_dual_threshold(scores, oracle_labels, lo, hi, ground_truth=truth)
                )
    else:
        for lo in grid:
            for hi in grid:
                if lo <= hi:
                    candidates.append(
                        evaluate_dual_threshold(scores, oracle_labels, lo, hi, ground_truth=truth)
                    )

    # 按 oracle_call_rate 升序，同等调用率下按 (f1, accuracy) 降序，提取单调 Pareto 前沿
    candidates.sort(key=lambda p: (round(p.oracle_call_rate, 6), -p.f1, -p.accuracy))

    frontier: list[TradeoffPoint] = []
    best_f1_so_far = -1.0
    for pt in candidates:
        if frontier and abs(pt.oracle_call_rate - frontier[-1].oracle_call_rate) < 1e-6:
            # 同一调用率只保留 F1 最高的点
            continue
        if pt.f1 >= best_f1_so_far - 1e-9:
            frontier.append(pt)
            best_f1_so_far = max(best_f1_so_far, pt.f1)

    return frontier


@dataclass(frozen=True)
class CrossValSummary:
    """K-Fold 交叉验证泛化汇总（在每折校准集上拟合阈值，在未见测试折上评估）。"""

    n_folds: int
    mean_f1: float
    std_f1: float
    mean_accuracy: float
    mean_oracle_call_rate: float
    std_oracle_call_rate: float
    mean_f1_drop: float
    folds: tuple[dict[str, Any], ...]
    mean_holdout_error_ucb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_folds": self.n_folds,
            "mean_f1": round(self.mean_f1, 4),
            "std_f1": round(self.std_f1, 4),
            "mean_accuracy": round(self.mean_accuracy, 4),
            "mean_oracle_call_rate": round(self.mean_oracle_call_rate, 4),
            "std_oracle_call_rate": round(self.std_oracle_call_rate, 4),
            "mean_llm_reduction_rate": round(1.0 - self.mean_oracle_call_rate, 4),
            "mean_f1_drop": round(self.mean_f1_drop, 4),
            "mean_holdout_error_ucb": (
                None if self.mean_holdout_error_ucb is None
                else round(self.mean_holdout_error_ucb, 4)
            ),
            "folds": list(self.folds),
        }


def cross_validate_calibration(
    scores: Sequence[float],
    oracle_labels: Sequence[bool],
    *,
    ground_truth: Sequence[bool] | None = None,
    n_folds: int = 5,
    max_f1_drop: float = 0.02,
    grid_size: int = 41,
    symmetric: bool = False,
    method: str = "empirical",
    alpha: float = 0.05,
    delta: float = 0.05,
) -> CrossValSummary:
    """分层 K-Fold 交叉验证：防止双阈值在校准集上过拟合，输出无偏泛化指标。

    每折将 ``(K-1)/K`` 样本作为校准集搜索 ``(tau_low, tau_high)``，
    再在留出的 ``1/K`` 未见测试集上评估端到端 F1 与大模型调用率。

    Args:
        method: ``"empirical"``（经验搜索）或 ``"lotus"``（Hoeffding/CP 统计校准）。
            ``"lotus"`` 会在训练折上校准、并在**留出测试折**上计算错误率 UCB，
            这才是对外可报告的泛化界（样本内的 ``calibrate_lotus_hoeffding``
            存在选择偏差）。
        alpha: ``method="lotus"`` 时允许的错误率上限。
        delta: ``method="lotus"`` 时的显著性水平，也用于留出折 UCB。
    """
    if method not in ("empirical", "lotus"):
        raise ValueError("method 只能是 'empirical' 或 'lotus'")
    n = len(scores)
    if n < 2:
        raise ValueError("交叉验证至少需要 2 条样本")
    k = max(2, min(int(n_folds), n))
    truth = list(oracle_labels if ground_truth is None else ground_truth)

    # 按正负标签分层轮转切分，保证每折正负比例均衡且结果完全确定
    pos_idx = [i for i, y in enumerate(truth) if y]
    neg_idx = [i for i, y in enumerate(truth) if not y]
    fold_bins: list[list[int]] = [[] for _ in range(k)]
    for rank, idx in enumerate(pos_idx):
        fold_bins[rank % k].append(idx)
    for rank, idx in enumerate(neg_idx):
        fold_bins[rank % k].append(idx)

    fold_records: list[dict[str, Any]] = []
    f1s: list[float] = []
    accs: list[float] = []
    calls: list[float] = []
    drops: list[float] = []
    ucbs: list[float] = []

    for fold_id in range(k):
        test_set = set(fold_bins[fold_id])
        train_idx = [i for i in range(n) if i not in test_set]
        test_idx = fold_bins[fold_id]

        if method == "lotus":
            cal = calibrate_lotus_hoeffding(
                [scores[i] for i in train_idx],
                [oracle_labels[i] for i in train_idx],
                alpha=alpha,
                delta=delta,
                grid_size=max(2, grid_size // 2),
            )
        else:
            cal = calibrate_thresholds(
                [scores[i] for i in train_idx],
                [oracle_labels[i] for i in train_idx],
                ground_truth=[truth[i] for i in train_idx],
                max_f1_drop=max_f1_drop,
                grid_size=grid_size,
                symmetric=symmetric,
            )
        test_pt = evaluate_dual_threshold(
            [scores[i] for i in test_idx],
            [oracle_labels[i] for i in test_idx],
            cal.tau_low,
            cal.tau_high,
            ground_truth=[truth[i] for i in test_idx],
        )
        f1s.append(test_pt.f1)
        accs.append(test_pt.accuracy)
        calls.append(test_pt.oracle_call_rate)
        drops.append(test_pt.f1_drop)

        # 留出折上的错误率上界：阈值只由训练折决定，这里的 UCB 不含选择偏差
        test_scores = [float(scores[i]) for i in test_idx]
        test_gold = [bool(oracle_labels[i]) for i in test_idx]
        test_errs = sum(
            1 for s, y in zip(test_scores, test_gold)
            if (s >= cal.tau_high and not y) or (s <= cal.tau_low and y)
        )
        holdout_ucb = _clopper_pearson_upper_bound(test_errs, len(test_idx), delta)
        ucbs.append(holdout_ucb)
        fold_records.append(
            {
                "fold": fold_id + 1,
                "tau_low": round(cal.tau_low, 4),
                "tau_high": round(cal.tau_high, 4),
                "test_f1": round(test_pt.f1, 4),
                "test_accuracy": round(test_pt.accuracy, 4),
                "test_oracle_call_rate": round(test_pt.oracle_call_rate, 4),
                "test_f1_drop": round(test_pt.f1_drop, 4),
                "test_error_ucb": round(holdout_ucb, 4),
            }
        )

    def _mean(xs: Sequence[float]) -> float:
        return sum(xs) / len(xs)

    def _std(xs: Sequence[float]) -> float:
        m = _mean(xs)
        return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))

    return CrossValSummary(
        n_folds=k,
        mean_f1=_mean(f1s),
        std_f1=_std(f1s),
        mean_accuracy=_mean(accs),
        mean_oracle_call_rate=_mean(calls),
        std_oracle_call_rate=_std(calls),
        mean_f1_drop=_mean(drops),
        folds=tuple(fold_records),
        mean_holdout_error_ucb=_mean(ucbs) if ucbs else None,
    )
