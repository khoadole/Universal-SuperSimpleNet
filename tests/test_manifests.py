import json
from pathlib import Path

import pytest

from ussn import manifests

pytestmark = pytest.mark.skipif(not Path("datasets/realiad_variety").exists(), reason="data not available")


def test_final_roles_are_disjoint_and_complete():
    r = manifests.final_roles()
    v = [set(r[k]) for k in ("source", "calibration", "T_var")]
    assert [len(x) for x in v] == [92, 20, 48] and len(set.union(*v)) == 160
    assert not set(r["R_test"]) & set(r["R_dev"]) and len(r["R_test"]) == 15


def test_source_and_calibration_lists_hold_no_final_product():
    r = manifests.final_roles()
    src = {i["category"] for i in manifests.get("src92")}
    assert src == set(r["source"])
    cal = manifests.get("cal20")
    assert {i["category"] for i in cal} == set(r["calibration"]) and not any(i["label"] for i in cal)


def test_development_lists_are_disjoint_from_development_training():
    s = json.loads(Path("splits/split_120_20_20.json").read_text())
    assert not {i["category"] for i in manifests.get("dev40")} & set(s["train"])


def test_no_unmasked_defect_in_source_mix():
    assert all(i["mask"] for i in manifests.get("src92") if i["label"])


def test_held_out_specimens_are_whole_and_left_out_of_training():
    from ussn.train import full_items
    src = full_items("datasets", manifests.final_roles()["source"])
    held = manifests.held_out_normals(src)
    keys = {i["key"] for i in held}
    assert keys == {i["key"] for i in manifests.get("src92_held")} and not any(i["label"] for i in held)
    rest = {(i["category"], i["sid"]) for i in src if not i["label"] and i["key"] not in keys}
    assert not rest & {(i["category"], i["sid"]) for i in held}
    assert len({i["category"] for i in held}) == 92
