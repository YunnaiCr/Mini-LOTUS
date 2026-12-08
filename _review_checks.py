"""审查用临时验证脚本（不修改被审代码）。"""
from __future__ import annotations

import math
import random
import sys

sys.path.insert(0, ".")

from cascade.calibration import (  # noqa: E402
    _binom_cdf,
    _clopper_pearson_upper_bound,
    _hoeffding_upper_bound,
    calibrate_lotus_hoeffding,
    calibrate_thresholds,
    cross_validate_calibration,
    evaluate_dual_threshold,
)


def cp_exact(k: int, n: int, delta: float) -> float:
    """用 math.comb 精确二项和独立复算 CP 上界。"""
    def cdf(p: float) -> float:
        if p <= 0:
            return 1.0
        if p >= 1:
            return 1.0 if k >= n else 0.0
        return sum(
            math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1)
        )

    lo, hi = k / n, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if cdf(mid) > delta:
            lo = mid
        else:
            hi = mid
    return hi


print("== 1) Clopper-Pearson 对照（math.comb 精确和 vs 模块实现）==")
cases = [
    (0, 20, 0.05), (2, 20, 0.05), (0, 1, 0.05), (1, 1, 0.05),
    (1, 2, 0.05), (5, 10, 0.05), (0, 300, 0.025), (30, 300, 0.025),
    (0, 600, 0.025), (3, 300, 1e-9), (299, 300, 0.05), (19, 20, 0.05),
]
for k, n, d in cases:
    a = _clopper_pearson_upper_bound(k, n, d)
    b = cp_exact(k, n, d)
    flag = "OK" if a >= b - 1e-12 and a - b < 1e-9 else "!!"
    print(f"  k={k:3d} n={n:3d} delta={d:<8g} module={a:.12f} exact={b:.12f} diff={a-b:+.2e} {flag}")

print("\n== 2) CP 自洽性：P(Bin(n,p_upper)<=k) 是否等于 delta ==")
for k, n, d in [(2, 20, 0.05), (0, 300, 0.025), (30, 300, 0.025)]:
    pu = _clopper_pearson_upper_bound(k, n, d)
    print(f"  k={k} n={n} delta={d}: cdf(p_upper)={_binom_cdf(k, n, pu):.10f}")

print("\n== 3) Hoeffding 界 ==")
for e, n, d in [(0, 100, 0.05), (10, 100, 0.05), (5, 300, 0.025), (0, 80, 0.025)]:
    r = math.sqrt(math.log(1 / d) / (2 * n))
    print(f"  errors={e} n={n} delta={d}: module={_hoeffding_upper_bound(e,n,d):.6f} "
          f"formula={min(1.0, e/n + r):.6f}")

print("\n== 4) 退化输入 ==")
def try_call(name, fn):
    try:
        r = fn()
        print(f"  {name}: OK -> {r}")
    except Exception as exc:  # noqa: BLE001
        print(f"  {name}: {type(exc).__name__}: {exc}")

try_call("evaluate n=0", lambda: evaluate_dual_threshold([], [], 0.2, 0.8))
try_call("calibrate n=0", lambda: calibrate_thresholds([], []))
try_call("lotus n=0", lambda: calibrate_lotus_hoeffding([], []))
try_call("lotus n=1", lambda: calibrate_lotus_hoeffding([0.9], [True], alpha=0.05, delta=0.05))
try_call("cv n=1", lambda: cross_validate_calibration([0.5], [True]))
try_call("cv n_folds=0", lambda: cross_validate_calibration([0.1, 0.9], [True, False], n_folds=0))
try_call("cv n_folds=9999", lambda: cross_validate_calibration([0.1, 0.9], [True, False], n_folds=9999))
try_call("lotus delta=0", lambda: calibrate_lotus_hoeffding([0.9] * 10, [True] * 10, alpha=0.05, delta=0.0))
try_call("lotus delta=1e-300", lambda: calibrate_lotus_hoeffding([0.9] * 10, [True] * 10, alpha=0.05, delta=1e-300))
try_call("lotus delta=-1", lambda: calibrate_lotus_hoeffding([0.9] * 10, [True] * 10, alpha=0.05, delta=-1.0))
try_call("lotus delta=2", lambda: calibrate_lotus_hoeffding([0.9] * 10, [True] * 10, alpha=0.05, delta=2.0))
try_call("lotus alpha=0", lambda: calibrate_lotus_hoeffding([0.9] * 10, [True] * 10, alpha=0.0))
try_call("lotus alpha=-1", lambda: calibrate_lotus_hoeffding([0.9] * 10, [True] * 10, alpha=-1.0))
try_call("lotus alpha=2", lambda: calibrate_lotus_hoeffding([0.9] * 10, [True] * 10, alpha=2.0))
try_call("lotus scores 全 0", lambda: calibrate_lotus_hoeffding([0.0] * 50, [False] * 50))
try_call("lotus scores 全 1", lambda: calibrate_lotus_hoeffding([1.0] * 50, [True] * 50))
try_call("lotus 全正类", lambda: calibrate_lotus_hoeffding([i / 99 for i in range(100)], [True] * 100))
try_call("lotus 全负类", lambda: calibrate_lotus_hoeffding([i / 99 for i in range(100)], [False] * 100))
try_call("eval tau 反序", lambda: evaluate_dual_threshold([0.2, 0.8], [True, False], 0.9, 0.1))
try_call("calibrate tau 反序? scores>1", lambda: calibrate_thresholds([1.7, 2.4, 0.3], [True, True, False]))

print("\n== 5) 保底解 (0,1) 与评估用 (-1,2) 不一致：分数恰为 0/1 ==")
scores = [0.0, 0.0, 1.0, 1.0, 0.0, 1.0]
labels = [False, True, False, True, False, True]  # 让所有约束都不满足 -> 触发保底
cal = calibrate_thresholds(scores, labels, max_f1_drop=0.0)
print(f"  calibrate_thresholds -> tau=({cal.tau_low},{cal.tau_high}) 报告的 point.oracle_call_rate={cal.point.oracle_call_rate}"
      f" f1={cal.point.f1}")
actual = evaluate_dual_threshold(scores, labels, cal.tau_low, cal.tau_high)
print(f"  用返回阈值重新评估 -> oracle_call_rate={actual.oracle_call_rate} f1={actual.f1} "
      f"(n_oracle={actual.n_oracle})")

lotus = calibrate_lotus_hoeffding(scores, labels, alpha=0.01, delta=0.05)
print(f"  lotus -> tau=({lotus.tau_low},{lotus.tau_high}) guaranteed={lotus.meta['statistical_guarantee_met']} "
      f"point.call={lotus.point.oracle_call_rate}")
actual_l = evaluate_dual_threshold(scores, labels, lotus.tau_low, lotus.tau_high)
print(f"  用返回阈值重新评估 -> oracle_call_rate={actual_l.oracle_call_rate} n_oracle={actual_l.n_oracle}")

print("\n== 6) 选择偏差（winner's curse）模拟 ==")
rng = random.Random(0)
alpha, delta, n = 0.05, 0.05, 300
reps = 600
false_guarantee = 0
guaranteed = 0
errs = []
for _ in range(reps):
    s = [rng.random() for _ in range(n)]
    y = [rng.random() < 0.5 for _ in range(n)]
    cal = calibrate_lotus_hoeffding(s, y, alpha=alpha, delta=delta, grid_size=51)
    if cal.meta["statistical_guarantee_met"]:
        guaranteed += 1
        # 真实（总体）错误率：y 与 s 独立，均匀分布 => 0.5*(1-hi) + 0.5*lo
        true_err = 0.5 * (1.0 - cal.tau_high) + 0.5 * cal.tau_low
        errs.append(true_err)
        if true_err > alpha:
            false_guarantee += 1
print(f"  重复 {reps} 次，guaranteed=True 的比例={guaranteed/reps:.3f}")
if guaranteed:
    print(f"  其中真实总体错误率 > alpha 的比例={false_guarantee/max(guaranteed,1):.3f} "
          f"(名义 delta={delta})；平均真实错误率={sum(errs)/len(errs):.4f}")
    print(f"  真实错误率分位数: max={max(errs):.4f} p90={sorted(errs)[int(0.9*len(errs))]:.4f}")

print("\n== 7) 单个候选阈值上是有效的（对照：固定 tau 的 UCB 覆盖率）==")
# 对固定阈值 tau_high=0.9，真实 err 率 = 0.5*0.1 = 0.05；检查 UCB<=alpha 的频率
cover = 0
for _ in range(2000):
    s = [rng.random() for _ in range(n)]
    y = [rng.random() < 0.5 for _ in range(n)]
    err = sum(1 for si, yi in zip(s, y) if si >= 0.9 and not yi)
    if _clopper_pearson_upper_bound(err, n, delta / 2) <= 0.05 / 2:
        cover += 1
print(f"  固定阈值(真实 err=0.05) 被判定合法的频率={cover/2000:.3f}（应≈0，因为 0.05>alpha/2）")

print("\n== 8) 交叉验证退化：正类极少 ==")
s = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
y = [False, False, False, False, False, False, False, False, True, True]
for k in (5, 10):
    try:
        cv = cross_validate_calibration(s, y, n_folds=k)
        print(f"  n_folds={k}: k={cv.n_folds} mean_f1={cv.mean_f1:.4f} std_f1={cv.std_f1:.4f} "
              f"calls={cv.mean_oracle_call_rate:.3f}")
        print("     folds:", [f["test_f1"] for f in cv.folds])
    except Exception as exc:  # noqa: BLE001
        print(f"  n_folds={k}: {type(exc).__name__}: {exc}")

print("\n== 9) 分数超出 [0,1] 时的行为 ==")
sc = [1.7, 2.4, 0.3, -0.5, 0.9, 1.2]
lb = [True, True, False, False, True, True]
print("  _candidate_grid 会把分位数截断到 [0,1]，但评估仍用原始分数：")
cal = calibrate_thresholds(sc, lb, max_f1_drop=0.1)
print(f"  scores={sc} -> tau=({cal.tau_low},{cal.tau_high}) point={cal.point.to_dict()}")
print("  注意 tau_high 最大 1.0，而所有 1.2/1.7/2.4 的行都 >=1.0，全部被直接判 True")
