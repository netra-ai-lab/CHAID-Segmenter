"""Tests for the raw tree export API (tree_frame / tree_dict)."""
import json

import numpy as np
import pandas as pd

import setup_tests  # noqa: F401,E402
from chaid_segmenter import ChaidSegmenter  # noqa: E402
from chaid_segmenter.layout import compute_layout  # noqa: E402


def _fit():
    rng = np.random.RandomState(2)
    n = 1500
    age = rng.uniform(18, 70, n)
    region = rng.choice(["PP", "SR"], n)
    target = (rng.uniform(0, 1, n) < np.where(age < 30, 0.5, 0.1)).astype(int)
    df = pd.DataFrame({"age": age, "region": region, "dpd90": target})
    seg = ChaidSegmenter(
        target="dpd90", positive_class=1,
        predictors={"age": {"method": "equal_width", "bins": 4},
                    "region": {"method": "nominal"}},
        max_depth=2, min_child_node_size=0.05,
    )
    return seg.fit(df)


def test_tree_frame_has_one_row_per_node():
    seg = _fit()
    frame = seg.tree_frame()
    node_ids = {n.node_id for n in seg.tree}
    assert isinstance(frame, pd.DataFrame)
    assert set(frame["node_id"]) == node_ids
    assert len(frame) == len(node_ids)


def test_tree_frame_root_row():
    seg = _fit()
    frame = seg.tree_frame()
    layout = compute_layout(seg.tree)
    root = frame.loc[frame["node_id"] == layout["root_id"]].iloc[0]
    assert pd.isna(root["parent_id"])
    assert pd.isna(root["branch_label"])
    assert pd.isna(root["branch_variable"])
    assert root["population_pct"] == 1.0
    assert set(root["children"]) == set(layout["children"].get(layout["root_id"], []))


def test_tree_frame_terminal_rows_match_segments():
    seg = _fit()
    frame = seg.tree_frame()
    terminal_ids = {s.node_id for s in seg.segments()}
    frame_terminal_ids = set(frame.loc[frame["is_terminal"], "node_id"])
    assert frame_terminal_ids == terminal_ids


def test_tree_dict_matches_layout_structure():
    seg = _fit()
    tree = seg.tree_dict()
    layout = compute_layout(seg.tree)
    assert tree["node_id"] == layout["root_id"]
    assert tree["parent_id"] is None

    def _ids(node):
        yield node["node_id"]
        for child in node["children"]:
            yield from _ids(child)

    assert set(_ids(tree)) == {n.node_id for n in seg.tree}

    def _check_children(node):
        expected = set(layout["children"].get(node["node_id"], []))
        assert {c["node_id"] for c in node["children"]} == expected
        for child in node["children"]:
            _check_children(child)

    _check_children(tree)


def test_tree_dict_is_json_serializable():
    seg = _fit()
    tree = seg.tree_dict()
    json.dumps(tree)  # must not raise
