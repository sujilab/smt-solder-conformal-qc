import numpy as np
import pandas as pd

from src.det import corrupt, quality, reliability as rl


def _img(seed=0):
    rng = np.random.default_rng(seed)
    import cv2
    # 8px 격자와 어긋나는 크기에서 부드럽게 확대 (원본이 JPEG 블록처럼 보이지 않도록)
    return cv2.resize(rng.integers(0, 256, (73, 73, 3), dtype=np.uint8), (512, 512), interpolation=cv2.INTER_CUBIC)


def test_metrics_respond_to_corruptions():
    img = _img()
    m0 = quality.metrics(img)
    mb = quality.metrics(corrupt.apply(img, "blur", 3.5, "s"))
    mj = quality.metrics(corrupt.apply(img, "jpeg", 6, "s"))
    mc = quality.metrics(corrupt.apply(img, "bright_contrast", 0.45, "s"))
    assert mb["log_lap_var"] < m0["log_lap_var"] and mb["log_tenengrad"] < m0["log_tenengrad"]
    assert mc["log_rms_contrast"] < m0["log_rms_contrast"]
    assert mj["blockiness"] > m0["blockiness"]


def test_blockiness_detects_8x8_grid():
    flat = np.full((64, 64), 100, np.uint8)
    blocks = flat.copy()
    for i in range(0, 64, 8):
        blocks[i:i + 8, :] += np.uint8(i % 16)  # 8행마다 값이 바뀜 → 경계에서만 차이
    assert quality.blockiness(blocks) > 10 * max(quality.blockiness(flat), 1e-3)


def test_bins_and_merge():
    edges = quality.bin_edges(np.linspace(0, 1, 101))
    assert np.allclose(edges, [0.70, 0.85])
    assert quality.assign_bins(np.array([0.1, 0.71, 0.8, 0.86, 0.99]), edges).tolist() == [0, 1, 1, 2, 2]
    assert quality.merge_small_bins([800, 150, 150], 99) == [0, 1, 2]
    assert quality.merge_small_bins([800, 150, 60], 99) == [0, 1, 1]
    assert quality.merge_small_bins([800, 40, 60], 99) == [0, 1, 1]
    assert quality.merge_small_bins([800, 40, 30], 99) == [0, 0, 0]


def test_mix_assignment_rate_nested_deterministic():
    stems = [f"x{i}" for i in range(4000)]
    a = rl.mix_assignment(stems, 0.3)
    b = rl.mix_assignment(stems, 0.3)
    assert a.equals(b)
    rate = (a.corruption != "none").mean()
    assert 0.27 < rate < 0.33
    assert set(a[a.corruption != "none"].level) == {1, 2, 3}
    assert set(a[a.corruption != "none"].corruption) == set(corrupt.CORRUPTIONS)
    z = rl.mix_assignment(stems, 0.0)
    assert (z.corruption == "none").all()
    c = rl.mix_assignment(stems, 0.5)
    hit = a.corruption != "none"
    assert (c[hit].corruption.values == a[hit].corruption.values).all()


def test_calibration_and_metrics():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p_raw = 1 / (1 + np.exp(-(3 * (2 * y - 1) + rng.normal(0, 2, 2000))))
    p_raw = p_raw ** 0.3  # 과신 왜곡
    pc = rl.Platt().fit(p_raw, y).predict(p_raw)
    assert rl.ece(pc, y) < rl.ece(p_raw, y)
    assert rl.brier(pc, y) <= rl.brier(p_raw, y) + 1e-9
    assert rl.ece(np.array([0.2, 0.2]), np.array([0, 1])) == 0.3


def test_uncertainty_definitions():
    rows = []
    for k, p in enumerate([0.9, 0.9, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9]):  # TTA 6/8 탐지
        rows.append(("a", "none", 0, 0, k, p))
    for k in range(8):
        rows.append(("b", "none", 0, 0, k, 0.95))
    for m, p in [(1, 0.2), (2, 0.95)]:
        rows.append(("a", "none", 0, m, 0, p))
    sc = pd.DataFrame(rows, columns=["stem", "corruption", "level", "model_id", "tta_id", "p_nor3"])
    t = rl.uncertainty(sc, 0.5, "tta").set_index("stem")
    assert t.loc["a", "f_tta"] == 0.75 and np.isclose(t.loc["a", "u_tta_det"], 0.75)
    assert t.loc["b", "u_tta_det"] == 0 and t.loc["b", "u_tta_prob"] == 0
    e = rl.uncertainty(sc, 0.5, "ens").set_index("stem")
    assert np.isclose(e.loc["a", "f_ens"], 2 / 3)
    assert e.loc["a", "u_ens_logit_clip6"] <= e.loc["a", "u_ens_logit"]
