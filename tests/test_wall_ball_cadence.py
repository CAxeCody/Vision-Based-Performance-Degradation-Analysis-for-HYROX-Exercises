import numpy as np
import pytest

from review_wall_ball_cadence import measure_pair, pair_reason, summarize_blocks


def events(i, boundary_shift=0):
    return {"rep_id": i + 1, "eligible": True, "comparison_group": "one",
            "start_frame": 25*i + boundary_shift, "bottom_frame": 25*i + 8,
            "extension_frame": 25*i + 14, "end_frame": 25*(i+1) + boundary_shift,
            "flexion_proxy_frame": 25*i + 5,
            "metrics": {key: {"stable": True, "value": .1}
                        for key in ("pre_flexion_s", "flexion_to_bottom_s")}}


def inputs():
    return np.arange(401)/30, [{"knee_raw_deg": "142"} for _ in range(401)]


def make_pair(i):
    a, b = events(i), events(i+1)
    return dict(eligible=True, group="one", from_rep=i+1, to_rep=i+2, **measure_pair(a,b,*inputs()))


@pytest.mark.parametrize("shift", [-3,-1,1,3])
def test_fixed_landmarks_survive_moved_segment_boundary(shift):
    times, frames = inputs()
    before = measure_pair(events(2),events(3),times,frames)["seconds"]
    after = measure_pair(events(2,shift),events(3,shift),times,frames)["seconds"]
    assert after["extension_to_flexion"] == before["extension_to_flexion"]
    assert after["period"] == before["period"]
    assert after["extension_to_boundary"] - before["extension_to_boundary"] == pytest.approx(shift/30)
    assert after["boundary_to_flexion"] - before["boundary_to_flexion"] == pytest.approx(-shift/30)
    assert after["extension_to_boundary"] + after["boundary_to_flexion"] == pytest.approx(after["extension_to_flexion"])


@pytest.mark.parametrize("missing", ["extension", "flexion", "unstable"])
def test_missing_phase_evidence_abstains_while_bottom_period_remains(missing):
    a,b = events(1),events(2)
    times,frames = inputs()
    if missing == "unstable":
        b["metrics"]["pre_flexion_s"]["stable"] = False
    else:
        idx = a["extension_frame"] if missing == "extension" else b["flexion_proxy_frame"]
        frames[idx]["knee_raw_deg"] = ""
    pair = measure_pair(a,b,times,frames)
    assert pair["seconds"]["extension_to_flexion"] is None
    assert pair["seconds"]["period"] == pytest.approx(25/30)
    absent = "extension" if missing == "extension" else "next_flexion"
    assert pair["source_pts_s"][absent] is None


def test_withheld_pair_splits_even_when_source_group_name_is_shared():
    pairs = [make_pair(i) for i in range(13)]
    pairs[6] = dict(eligible=False,from_rep=7,to_rep=8,group="one")
    blocks, comparisons, leftovers = summarize_blocks(pairs)
    assert [(b["from_rep"],b["to_rep"]) for b in blocks] == [(1,6),(8,13)]
    assert comparisons == [] and leftovers == [[6,7],[13,14]]


def test_layout_counts_intervals_not_bottoms_and_does_not_impute_missing_phase():
    pairs = [make_pair(i) for i in range(11)]
    pairs[3]["seconds"]["extension_to_flexion"] = None
    blocks, comparisons, leftover = summarize_blocks(pairs)
    assert len(blocks) == 2 and leftover == [[11,12]]
    assert blocks[0]["mean_seconds"]["extension_to_flexion"] is None
    assert comparisons[0]["change_seconds"]["extension_to_flexion"] is None
    assert comparisons[0]["change_seconds"]["period"] == pytest.approx(0)


def test_different_views_cannot_share_a_comparison():
    pairs = [make_pair(i) for i in range(10)]
    for p in pairs[5:]:
        p["group"] = "two"
    assert summarize_blocks(pairs)[1] == []


def test_source_exclusions_clock_and_observations_gate_the_pair():
    _, frames = inputs()
    a,b = events(1),events(2)
    assert pair_reason(a,b,frames,set(),True,0.) is None
    assert pair_reason(a,b,frames,{b["rep_id"]},True,0.) is not None
    assert pair_reason(a,b,frames,set(),False,0.) is not None
    assert pair_reason(a,b,frames,set(),True,.005) is not None
    frames[b["bottom_frame"]]["knee_raw_deg"] = "nan"
    assert pair_reason(a,b,frames,set(),True,0.) is not None
