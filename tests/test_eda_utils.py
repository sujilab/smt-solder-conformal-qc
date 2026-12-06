import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import eda_utils
from eda_utils import SENSOR_COLS, abspath, load_boxes, load_manifest, load_sensors, save_fig, setup_style


# ── Task 1 ──
def test_manifest():
    m = load_manifest()
    assert len(m) == 11637 and m.stem.is_unique and m.defect_types.notna().all()


def test_abspath_from_other_cwd(tmp_path, monkeypatch):
    rel = load_manifest().img_path[0]
    monkeypatch.chdir(tmp_path)
    assert abspath(rel).exists()


def test_sensors_small():
    s = load_sensors(load_manifest().head(3), cache=False)
    assert len(s) == 15
    assert list(s.columns) == ["stem", "t", "timestamp", *SENSOR_COLS]
    assert s[SENSOR_COLS].notna().all().all()


def test_boxes_small():
    m = load_manifest().head(20)
    b = load_boxes(m, cache=False)
    assert len(b) == m.n_bbox.sum()
    assert set(b.columns) >= {"stem", "category", "is_defect", "dtype", "x", "y", "w", "h", "area"}


def test_save_fig_korean(tmp_path, monkeypatch):
    monkeypatch.setattr(eda_utils, "FIG", tmp_path)
    setup_style()
    fig, ax = plt.subplots()
    ax.set_title("한글 제목")
    p = save_fig(fig, 1, "t")
    assert p.name == "fig2_01_t.png"
    assert round(Image.open(p).info["dpi"][0]) == 300
    assert "NanumGothic" in plt.rcParams["font.family"][0]


# ── Task 2 ──
import cv2
import numpy as np


def test_image_stats_uniform():
    s = eda_utils.image_stats(np.full((64, 64, 3), 128, np.uint8))
    assert s["contrast"] == 0 and s["sharpness"] == 0 and s["brightness"] == 128


def test_blur_lowers_sharpness():
    img = (np.random.default_rng(0).random((64, 64, 3)) * 255).astype(np.uint8)
    assert eda_utils.image_stats(cv2.GaussianBlur(img, (7, 7), 3))["sharpness"] < eda_utils.image_stats(img)["sharpness"]


def test_dhash_identity_and_distance():
    img = (np.random.default_rng(1).random((64, 64, 3)) * 255).astype(np.uint8)
    h = eda_utils.dhash
    assert eda_utils.hamming(h(img), h(img.copy())) == 0
    assert eda_utils.hamming(h(img), h(255 - img)) > 32


def test_image_table_uses_jpg_upper_and_cache(tmp_path, monkeypatch):
    m = load_manifest()
    m = m[m.img_path.str.endswith(".JPG")].head(2)
    assert len(m) == 2
    monkeypatch.setattr(eda_utils, "OUT", tmp_path)
    t1 = eda_utils.load_image_table(m)
    assert len(t1) == 2 and (tmp_path / "image_stats.parquet").exists()

    def boom(*_):
        raise AssertionError("recomputed")

    monkeypatch.setattr(eda_utils, "image_stats", boom)
    assert eda_utils.load_image_table(m).equals(t1)


# ── Task 3 ──
import pandas as pd


def test_clip_fraction():
    B = eda_utils.SENSOR_BOUNDS
    s = pd.DataFrame({"stem": ["a"] * 5, "t": range(5), **{c: [B[c][0]] * 5 for c in SENSOR_COLS}})
    cf = eda_utils.clip_fraction(s)
    assert (cf.at_low == 1).all() and (cf.at_high == 0).all() and (cf.sample_any == 1).all()


def _ts(start):
    return [pd.Timestamp(start) + pd.Timedelta(seconds=i) for i in range(5)]


def test_overlapping_pairs_includes_zero_gap():
    m = pd.DataFrame({"stem": ["a", "b", "c"], "vendor": "C", "date": "20250906",
                      "shot_time": pd.to_datetime(["2025-09-06 09:00:00"] * 2 + ["2025-09-06 09:00:03"])})
    s = pd.concat([
        pd.DataFrame({"stem": k, "t": range(5), "timestamp": _ts(v), **{c: [x] * 5 for c in SENSOR_COLS}})
        for k, v, x in [("a", "2025-09-06 09:00:00", 1.0), ("b", "2025-09-06 09:00:00", 1.0),
                        ("c", "2025-09-06 09:00:03", 2.0)]
    ])
    p = eda_utils.overlapping_pairs(m, s).set_index(["stem_a", "stem_b"])
    assert p.loc[("a", "b"), "gap_s"] == 0 and p.loc[("a", "b"), "n_shared_ts"] == 5
    assert p.loc[("a", "b"), "max_abs_diff_temperature"] == 0
    assert p.loc[("a", "c"), "n_shared_ts"] == 2 and p.loc[("a", "c"), "max_abs_diff_temperature"] == 1.0


def test_overlapping_pairs_respects_session():
    m = pd.DataFrame({"stem": ["a", "b"], "vendor": ["A", "B"], "date": "20250906",
                      "shot_time": pd.to_datetime(["2025-09-06 09:00:00"] * 2)})
    s = pd.concat([pd.DataFrame({"stem": k, "t": range(5), "timestamp": _ts("2025-09-06 09:00:00"),
                                 **{c: [0.0] * 5 for c in SENSOR_COLS}}) for k in "ab"])
    assert len(eda_utils.overlapping_pairs(m, s)) == 0


def test_near_duplicates():
    t = pd.DataFrame({"stem": ["a", "b", "c"], "dhash": pd.Series([0b1010, 0b1011, 0xFFFF_FFFF_0000_0000], dtype="uint64")})
    d = eda_utils.near_duplicates(t)
    assert set(map(tuple, d[["stem_a", "stem_b"]].values)) == {("a", "b")} and d.dist.tolist() == [1]
