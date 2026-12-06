import json

import pandas as pd
import pytest

from det.convert_yolo import CLASSES, annotations_to_yolo, sample_to_yolo

CATS = [{"id": 1, "name": "정상_냉납"}, {"id": 2, "name": "불량_냉납"}, {"id": 3, "name": "불량_납금감/핀홀"}]


def _ann(cat, bbox):
    return {"category_id": cat, "bbox": bbox}


def test_normal_boxes_are_dropped_and_defect_box_normalized():
    lines = annotations_to_yolo([_ann(1, [0, 0, 100, 100]), _ann(2, [128, 256, 256, 128])], CATS, 512, 512)
    assert len(lines) == 1
    cls, xc, yc, w, h = lines[0].split()
    assert int(cls) == CLASSES.index("cold_joint")
    assert [float(v) for v in (xc, yc, w, h)] == pytest.approx([0.5, 0.625, 0.5, 0.25])


def test_slash_in_class_name_and_single_class():
    multi = annotations_to_yolo([_ann(3, [0, 0, 512, 512])], CATS, 512, 512)
    single = annotations_to_yolo([_ann(3, [0, 0, 512, 512])], CATS, 512, 512, single=True)
    assert multi[0].split()[0] == str(CLASSES.index("pinhole"))
    assert single[0].split()[0] == "0"


def test_box_is_clipped_to_image():
    (line,) = annotations_to_yolo([_ann(2, [500, -10, 50, 50])], CATS, 512, 512)
    xc, yc, w, h = map(float, line.split()[1:])
    assert -1e-6 <= xc - w / 2 and xc + w / 2 <= 1 + 1e-6  # 소수 6자리 반올림 허용
    assert -1e-6 <= yc - h / 2 and yc + h / 2 <= 1 + 1e-6
    assert w == pytest.approx(12 / 512, abs=1e-6) and h == pytest.approx(40 / 512, abs=1e-6)


def test_unknown_defect_class_raises():
    with pytest.raises(KeyError):
        annotations_to_yolo([_ann(9, [0, 0, 10, 10])], [{"id": 9, "name": "불량_역삽"}], 512, 512)


def test_real_samples_match_manifest_labels():
    m = pd.read_csv("splits/splits.csv").groupby("label").head(20)
    for r in m.itertuples():
        lines = sample_to_yolo(r.json_path)
        assert (len(lines) > 0) == (r.label == 1), r.stem
        j = json.load(open(r.json_path, encoding="utf-8"))
        names = {c["id"]: c["name"] for c in j["categories"]}
        n_def = sum(names[a["category_id"]].startswith("불량_") for a in j["annotations"])
        assert len(lines) == n_def
