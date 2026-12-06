import pandas as pd

from exclusions import drop_excluded, load_excluded

BAD = "SD_DEF_CC_C_20250906-153447_01091"


def test_exclusion_list_has_ambiguous_cold_joint_sample_with_reason():
    ex = load_excluded()
    assert BAD in set(ex.stem)
    assert ex.set_index("stem").loc[BAD, "reason"].strip() != ""


def test_drop_excluded_removes_only_listed_stems():
    m = pd.DataFrame({"stem": [BAD, "SD_NOR_CC_A_20250821-114528_00043"], "split": ["train", "train"]})
    out = drop_excluded(m)
    assert list(out.stem) == ["SD_NOR_CC_A_20250821-114528_00043"]


def test_modeling_set_is_full_manifest_minus_one():
    m = pd.read_csv("splits/splits.csv")
    out = drop_excluded(m)
    assert len(out) == len(m) - 1 == 11636
    assert BAD not in set(out.stem)
