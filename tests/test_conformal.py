import numpy as np
import pandas as pd

from src.det import conformal as cf


def test_threshold_kth_value_and_small_group():
    risk = np.array([0.1, 0.2, 0.3, 0.4, 0.9, 0.05])
    label = np.array([1, 1, 1, 1, 0, 1])
    group = np.array([0, 0, 0, 0, 0, 1])
    # 구간 0: 불량 4개, α=0.4 → k=⌊0.4·5⌋=2 → τ=0.2 / 구간 1: 불량 1개, k=⌊0.4·2⌋=0 → −inf
    tau = cf.thresholds(risk, label, group, 0.4, 2)
    assert tau[0] == 0.2 and np.isneginf(tau[1])
    assert cf.auto_pass(risk, group, tau).tolist() == [True, False, False, False, False, False]


def test_coverage_holds_on_exchangeable_data():
    """교환가능한 데이터에서 반복하면 평균 실측 미검률 ≤ α (conformal 보장)."""
    rng = np.random.default_rng(0)
    alpha, misses = 0.05, []
    for _ in range(400):
        n = 400
        y = rng.integers(0, 2, n)
        r = rng.normal(y * 2.0, 1.0)
        g = (rng.random(n) < 0.3).astype(int)
        cal, ev = slice(0, 200), slice(200, 400)
        tau = cf.thresholds(r[cal], y[cal], g[cal], alpha, 2)
        p = cf.auto_pass(r[ev], g[ev], tau)
        misses.append(p[y[ev] == 1].mean())
    assert np.mean(misses) <= alpha + 0.005


def test_pass_set_defect_rate():
    assert np.isclose(cf.pass_set_defect_rate(0.01, 0.9, 0.05), 0.05 * 0.01 / (0.05 * 0.01 + 0.95 * 0.9))
    assert np.isnan(cf.pass_set_defect_rate(0.0, 0.0, 0.5))


def test_simulate_actions_counts():
    df = pd.DataFrame({"label": [0, 0, 1, 1, 0, 1, 0, 1, 0, 1]})
    passed = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], bool)
    risk = np.arange(10) / 10
    g = np.array([0, 0, 0, 0, 9, 0, 0, 0, 0, 0], float)        # 4번(정상)이 재검사 1순위
    rec = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0], bool)       # 다시 찍으면 통과
    out = cf.simulate_actions(df, passed, risk, g, rec, recapture_cap=0.1, worker_cap=0.2, sensitivity=0.95)
    assert out["recapture"] == 1 and out["recapture_pass"] == 1
    assert out["worker"] == 2 and out["hold"] == 5             # 작업자: 남은 것 중 위험 낮은 2, 3번
    assert np.isclose(out["final_miss_rate"], 0.05 * 2 / 5)    # 작업자가 본 불량 2개 × 5%
    assert np.isclose(out["final_normal_ship_rate"], 3 / 5)
