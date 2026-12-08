import numpy as np
import pandas as pd

from src.det import experiments as ex


def test_choose_levels_targets_distinct_ordered():
    assert ex.choose_levels([0, 10, 30, 80, 160, 400], [35, 87, 175]) == [2, 3, 4]
    # 목표가 한쪽에 몰려도 서로 다른 인덱스, 강도 순
    assert ex.choose_levels([0, 0, 1, 2, 300, 500], [35, 87, 175]) == [3, 4, 5]
    # 전부 목표 미달이면 상위 3개
    assert ex.choose_levels([0, 1, 2, 3, 4, 5], [35, 87, 175]) == [3, 4, 5]
    # 전부 목표 초과면 하위 쪽
    assert ex.choose_levels([500, 600, 700, 800, 900, 1000], [35, 87, 175]) == [0, 1, 2]


def test_sweep_table_counts():
    stems = [f"s{i}" for i in range(6)]
    labels = pd.Series([1, 1, 1, 1, 0, 0], index=stems)
    orig = [0.96, 0.95, 0.99, 0.97, 0.1, 0.2]
    blur = [0.1, 0.95, 0.99, 0.97, 0.99, 0.2]  # s0: 불량 놓침(회복 가능), s4: 정상 과검(회복 가능)
    df = pd.DataFrame({
        "stem": stems * 2, "corruption": ["none"] * 6 + ["blur"] * 6,
        "level": [0] * 6 + [1] * 6, "s": [0.0] * 6 + [1.5] * 6, "p_nor3": orig + blur})
    tab, t = ex.sweep_table(df, labels, rec=1.0)  # 원본 불량 4개 모두 맞도록 t_op = 최소 점수
    row = tab[tab.corruption == "blur"].iloc[0]
    assert row.n_rec == 2 and row.n_fn == 1 and row.n_fp == 1
    assert tab[tab.corruption == "none"].iloc[0].n_fn == 0
    sel = ex.select_levels(tab, n_images=6, fracs=(0.1,))
    assert sel == {"blur": [1.5]}


def test_yolo_boxes_px_and_masks():
    gt = ex.yolo_boxes_px("0 0.5 0.5 0.2 0.1\n3 0.1 0.1 0.4 0.4\n", (100, 200))
    assert gt.tolist() == [[80, 45, 120, 55], [0, 0, 60, 30]]
    assert ex.yolo_boxes_px("", (10, 10)).shape == (0, 4)
    ctrl = ex.control_boxes(gt, (100, 200), np.random.default_rng(0))
    assert ((ctrl[:, 2] - ctrl[:, 0]) == (gt[:, 2] - gt[:, 0])).all()
    assert all(ex._inter(c, g) == 0 for c in ctrl for g in gt)
    img = np.full((100, 200, 3), 10, np.uint8)
    img[0, 0] = 255
    m = ex.mask_boxes(img, gt)
    assert m.shape == img.shape and (m[45:55, 80:120] == m[50, 100]).all()
