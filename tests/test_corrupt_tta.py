import numpy as np
import pytest

from src.det import corrupt, tta


def _img(seed=0, h=512, w=512):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (h // 8, w // 8, 3), dtype=np.uint8)
    import cv2
    return cv2.resize(base, (w, h), interpolation=cv2.INTER_NEAREST)


@pytest.mark.parametrize("c", corrupt.CORRUPTIONS)
def test_corruption_deterministic_shape_dtype(c):
    img = _img()
    for s in corrupt.GRID[c]:
        a = corrupt.apply(img, c, s, "stemA")
        b = corrupt.apply(img, c, s, "stemA")
        assert a.shape == img.shape and a.dtype == np.uint8
        assert np.array_equal(a, b)
    assert corrupt.apply(img, "none", 0, "stemA") is img


@pytest.mark.parametrize("c", corrupt.CORRUPTIONS)
def test_corruption_strength_monotone(c):
    """강도 격자가 커질수록 원본과의 차이가 (거의) 단조 증가."""
    img = _img(1)
    d = [np.abs(corrupt.apply(img, c, s, "stemB").astype(int) - img).mean() for s in corrupt.GRID[c]]
    assert d[0] > 0
    assert all(b >= a * 0.98 for a, b in zip(d, d[1:])), d


def test_occlusion_rect_area_and_fixed_center():
    rng = lambda: corrupt.rng_for("s", "occlusion")
    rects = [corrupt.occlusion_rect((512, 512), s, rng()) for s in corrupt.GRID["occlusion"]]
    for s, (x1, y1, x2, y2) in zip(corrupt.GRID["occlusion"], rects):
        assert 0 <= x1 < x2 <= 512 and 0 <= y1 < y2 <= 512
        assert abs((x2 - x1) * (y2 - y1) / 512 ** 2 - s) < 0.01
    a, b = rects[0], rects[-1]
    assert a[0] >= b[0] - 1 and a[2] <= b[2] + 1  # 같은 중심 축선에서 크기만 커진다


@pytest.mark.parametrize("k", range(tta.K))
def test_tta_inverse_roundtrip(k):
    """원 이미지의 밝은 사각형이 변환 후 위치에서 역변환하면 원래 박스로 돌아온다."""
    h = w = 512
    img = np.zeros((h, w, 3), np.uint8)
    x1, y1, x2, y2 = 100, 150, 220, 300
    img[y1:y2, x1:x2] = 255
    t = tta.forward(img, k)
    assert t.shape == img.shape
    ys, xs = np.where(t[..., 0] > 200)
    found = np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]]) / [w, h, w, h]
    back = tta.inverse(found, k, img.shape)[0] * [w, h, w, h]
    assert np.allclose(back, [x1, y1, x2, y2], atol=2.5), (tta.TTA[k], back)


def test_tta_inverse_clips():
    out = tta.inverse(np.array([[0.0, 0.0, 1.0, 1.0]]), tta.TTA.index("zoom_out_0.9"), (512, 512))
    assert (out >= 0).all() and (out <= 1).all()
