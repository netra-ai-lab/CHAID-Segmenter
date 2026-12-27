"""One test per bug that once produced a wrong segment, label or error."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from setup_tests import CHAID, ROOT_FOLDER
from chaid_segmenter import ChaidSegmenter
from chaid_segmenter.binning import (
    CategoricalTargetBinner, EqualFrequencyBinner, EqualWidthBinner, _fmt_num,
)

WIDTH = {"method": "equal_width", "bins": 4}


def _events(rng, probability):
    return (rng.random(len(probability)) < probability).astype(int)


def _labels(seg):
    return {s.description for s in seg.segments()}


# -- engine: nominal ids ----------------------------------------------------
def test_nominal_ids_do_not_collide_with_original_values():
    col = CHAID.NominalColumn(np.array([-1, 0, 1, 1]))
    assert [col.metadata[i] for i in col.arr] == [-1, 0, 1, 1]


def test_nominal_more_than_ten_single_letter_categories():
    letters = list("abcdefghijklmno")
    col = CHAID.NominalColumn(np.array(letters))
    assert [col.metadata[i] for i in col.arr] == letters


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA, pd.NaT])
def test_nominal_treats_every_missing_marker_as_missing(missing):
    col = CHAID.NominalColumn(np.array(["b", missing, "a"], dtype=object))
    assert [col.metadata[i] for i in col.arr] == ["b", "<missing>", "a"]


def test_segmenter_splits_integer_codes_that_include_minus_one():
    rng = np.random.default_rng(0)
    k = rng.choice([-1, 0, 1], 1500)
    y = _events(rng, np.select([k == -1, k == 0], [.9, .4], .05))
    seg = ChaidSegmenter("y", {"k": "nominal"}, positive_class=1).fit(
        pd.DataFrame({"k": k, "y": y}))
    assert _labels(seg) == {"k = -1", "k = 0", "k = 1"}


# -- engine: ordinal gaps and missing codes ---------------------------------
def test_ordinal_missing_uses_the_int64_sentinel():
    col = CHAID.OrdinalColumn(np.array([0.0, np.nan, 2.0]))
    assert col.arr.tolist() == [0, np.iinfo(np.int64).min, 2]


def test_ordinal_gaps_stay_separate_unless_bridged():
    arr = np.array([1, 2, 5])
    assert list(CHAID.OrdinalColumn(arr).possible_groupings()) == [(1, 2)]
    col = CHAID.OrdinalColumn(arr, bridge_gaps=True)[np.array([True, True, True])].deep_copy()
    assert list(col.possible_groupings()) == [(1, 2), (2, 5)]
    col.group(2, 5)
    assert col.groups() == [[1], [2, 3, 4, 5]]


def test_a_few_outliers_do_not_discard_the_predictor():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 50, 3000)
    x[:5] = 100  # alone in the top bin, with an empty bin below them
    y = _events(rng, np.where(x > 25, .6, .1))
    df = pd.DataFrame({"x": x, "y": y})
    seg = ChaidSegmenter("y", {"x": WIDTH}, positive_class=1).fit(df)
    assert len(seg.segments()) == 2
    assert min(s.population for s in seg.segments()) >= 30
    assert seg.predict(df).notna().all()


def test_split_across_an_empty_bin():
    rng = np.random.default_rng(2)
    x = np.where(rng.random(2000) < .5, rng.uniform(0, 1, 2000), rng.uniform(9, 10, 2000))
    y = _events(rng, np.where(x > 5, .6, .1))
    seg = ChaidSegmenter("y", {"x": WIDTH}, positive_class=1).fit(pd.DataFrame({"x": x, "y": y}))
    assert len(seg.segments()) == 2


# -- missing targets and weights --------------------------------------------
@pytest.mark.parametrize("positive_class", [1, None])
def test_rows_without_a_target_are_dropped(positive_class):
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 10, 1500)
    y = _events(rng, np.where(x > 5, .6, .1)).astype(float)
    y[:300] = np.nan
    df = pd.DataFrame({"x": x, "y": y})
    with pytest.warns(UserWarning, match="300 of 1500 rows"):
        seg = ChaidSegmenter("y", {"x": WIDTH}, positive_class=positive_class).fit(df)
    assert seg.overall_rate == pytest.approx(np.nanmean(y))
    assert seg.root_total == 1200


def test_rows_without_a_weight_are_dropped_and_negative_weights_rejected():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"x": rng.uniform(0, 10, 600), "y": rng.integers(0, 2, 600),
                       "w": rng.uniform(1, 2, 600)})
    df.loc[:49, "w"] = np.nan
    with pytest.warns(UserWarning, match="50 of 600 rows"):
        seg = ChaidSegmenter("y", {"x": WIDTH}, positive_class=1, weight="w").fit(df)
    assert seg.root_total == pytest.approx(df["w"].sum())
    df["w"] = -1.0
    with pytest.raises(ValueError, match="negative"):
        ChaidSegmenter("y", {"x": WIDTH}, positive_class=1, weight="w").fit(df)


# -- weights ----------------------------------------------------------------
def test_weighted_continuous_reports_weighted_mean_and_population():
    rng = np.random.default_rng(5)
    g = rng.choice(["a", "b"], 1000)
    w = rng.choice([1.0, 4.0], 1000)
    y = np.where(g == "a", 10, 20) + w + rng.normal(0, 1, 1000)
    df = pd.DataFrame({"g": g, "y": y, "w": w})
    seg = ChaidSegmenter("y", {"g": "nominal"}, weight="w").fit(df)
    assert seg.overall_rate == pytest.approx(np.average(y, weights=w))
    assert seg.root_total == pytest.approx(w.sum())
    for s in seg.segments():
        part = df[df["g"] == s.description[-1]]
        assert s.rate == pytest.approx(np.average(part["y"], weights=part["w"]))
        assert s.population == pytest.approx(part["w"].sum())


def test_weights_alone_do_not_create_a_continuous_split():
    """The split used to test y * w, so uneven weights looked like a difference."""
    rng = np.random.default_rng(6)
    g = np.repeat(["a", "b"], 500)
    df = pd.DataFrame({"g": g, "y": np.tile(rng.normal(100, 5, 500), 2),
                       "w": np.where(g == "a", 1.0, 3.0)})
    seg = ChaidSegmenter("y", {"g": "nominal"}, weight="w").fit(df)
    assert _labels(seg) == {"(all)"}


def test_weighted_f_matches_weighted_least_squares():
    from CHAID.stats import weighted_f_oneway
    rng = np.random.default_rng(7)
    sizes = [40, 60, 50]
    ys = [rng.normal(m, 2, n) for m, n in zip([1, 2, 1.5], sizes)]
    ws = [rng.uniform(.5, 3, n) for n in sizes]

    y, root_w = np.concatenate(ys), np.sqrt(np.concatenate(ws))
    dummies = np.eye(3)[np.repeat([0, 1, 2], sizes)]
    rss = [np.linalg.lstsq(x * root_w[:, None], y * root_w, rcond=None)[1][0]
           for x in (np.ones((150, 1)), dummies)]
    expected_f = ((rss[0] - rss[1]) / 2) / (rss[1] / 147)
    f, p = weighted_f_oneway(ys, ws)
    assert f == pytest.approx(expected_f)
    assert p == pytest.approx(sps.f.sf(expected_f, 2, 147))

    ones = [np.ones(n) for n in sizes]
    assert weighted_f_oneway(ys, ones) == pytest.approx(tuple(sps.f_oneway(*ys)))


def test_fractional_child_size_follows_the_weight_total():
    rng = np.random.default_rng(8)
    g = rng.choice(["a", "b"], 1000)
    y = _events(rng, np.where(g == "a", .7, .1))
    df = pd.DataFrame({"g": g, "y": y, "w": 0.1})
    seg = ChaidSegmenter("y", {"g": "nominal"}, positive_class=1, weight="w",
                         min_child_node_size=0.2, min_parent_node_size=2).fit(df)
    assert len(seg.segments()) == 2


# -- binning and labels -----------------------------------------------------
@pytest.mark.parametrize("value, text", [
    (25.0, "25"), (24.98591, "24.9859"), (0.25, "0.25"), (-3.5, "-3.5"),
    (1234567.5, "1234567.5"), (1.2e-06, "0.0000012"), (-1e-05, "-0.00001"),
    (0.0, "0"), (-0.0, "0"), (float("inf"), "inf"), (0.99999999, "1"),
])
def test_edges_are_readable_and_not_rounded_away(value, text):
    assert _fmt_num(value) == text


@pytest.mark.parametrize("binner", [EqualWidthBinner(4), EqualFrequencyBinner(4)])
def test_infinite_values_do_not_break_the_edges(binner):
    binner.fit(np.array([-np.inf, 1, 2, 3, 4, 5, np.inf, np.nan]))
    assert len(binner.edges) and np.isfinite(binner.edges).all()


def test_equal_frequency_never_makes_an_empty_first_bin():
    x = np.array([0.0] * 60 + list(range(1, 41)))
    with pytest.warns(UserWarning, match="Tied values"):
        b = EqualFrequencyBinner(4).fit(x)
    assert set(b.transform(x)) == set(range(b.n_bins))


def test_integer_categories_keep_integer_labels_next_to_float_predictors():
    rng = np.random.default_rng(9)
    k = rng.choice([1, 2], 1000)
    y = _events(rng, np.where(k == 1, .6, .1))
    df = pd.DataFrame({"k": k, "x": rng.random(1000), "y": y})
    seg = ChaidSegmenter("y", {"k": "nominal", "x": WIDTH}, positive_class=1,
                         max_depth=1).fit(df)
    assert _labels(seg) == {"k = 1", "k = 2"}


def test_datetime_categories_are_labelled_and_predicted():
    rng = np.random.default_rng(10)
    d = rng.choice(pd.to_datetime(["2024-01-01", "2024-02-01"]).to_numpy("datetime64[ns]"), 800)
    y = _events(rng, np.where(d == d.min(), .6, .1))
    df = pd.DataFrame({"d": d, "y": y})
    seg = ChaidSegmenter("y", {"d": "nominal"}, positive_class=1).fit(df)
    assert {label[:14] for label in _labels(seg)} == {"d = 2024-01-01", "d = 2024-02-01"}
    assert seg.predict(df).notna().all()


def test_nullable_columns_with_missing_values():
    rng = np.random.default_rng(11)
    x = pd.Series(rng.uniform(0, 10, 900), dtype="Float64")
    s = pd.Series(rng.choice(["a", "b"], 900), dtype="string")
    y = _events(rng, np.where(x > 5, .7, .1))
    x[:90], s[:90] = pd.NA, pd.NA
    df = pd.DataFrame({"x": x, "s": s, "y": y})
    seg = ChaidSegmenter("y", {"x": WIDTH, "s": "nominal"}, positive_class=1).fit(df)
    assert seg.predict(df).notna().all()
    assert "missing" in " ".join(_labels(seg))


# -- supervised categorical grouping ----------------------------------------
def test_categorical_binner_handles_missing_unseen_and_float_ids():
    pytest.importorskip("optbinning")
    rng = np.random.default_rng(12)
    ids = rng.integers(1, 9, 2000)
    y = _events(rng, np.where(ids > 4, .7, .1))
    x = ids.astype(float)
    x[:100] = np.nan  # a gap turns integer ids into floats
    b = CategoricalTargetBinner(max_bins=4).fit(x, y)
    assert np.isnan(b.transform([np.nan, None, pd.NA])).all()
    assert (b.transform([1, 8]) == b.transform([1.0, 8.0])).all()
    assert set(b.cat_to_code) == set("12345678")  # not "1.0", "2.0", ...

    # an unseen id is neither missing nor in any group
    assert not np.isnan(b.transform([99])).any()
    assert b.transform([99])[0] not in b.code_to_cats


def test_predict_gives_na_for_an_unseen_grouped_id():
    pytest.importorskip("optbinning")
    rng = np.random.default_rng(13)
    ids = rng.integers(1, 9, 2000).astype(str).astype(object)
    y = _events(rng, np.isin(ids, list("5678")) * .6 + .1)
    ids[:200] = None
    seg = ChaidSegmenter("y", {"id": {"method": "target", "categorical": True}},
                         positive_class=1).fit(pd.DataFrame({"id": ids, "y": y}))
    pred = seg.predict(pd.DataFrame({"id": ["1", None, "never seen"]}))
    assert pred.isna().tolist() == [False, False, True]


# -- outputs ----------------------------------------------------------------
def test_lift_is_undefined_when_the_overall_mean_is_zero():
    rng = np.random.default_rng(14)
    g = np.repeat(["a", "b"], 500)
    y = np.where(g == "a", 1.1, -1.1) + rng.normal(0, .3, 1000)
    y -= y.mean()
    seg = ChaidSegmenter("y", {"g": "nominal"}).fit(pd.DataFrame({"g": g, "y": y}))
    assert len(seg.segments()) == 2
    assert all(np.isnan(s.lift) for s in seg.segments())


def test_predict_as_dict_is_strict_json():
    rng = np.random.default_rng(15)
    g = rng.choice(["a", "b"], 600)
    df = pd.DataFrame({"g": g, "y": _events(rng, np.where(g == "a", .7, .1))})
    seg = ChaidSegmenter("y", {"g": "nominal"}, positive_class=1).fit(df)
    new = pd.DataFrame({"g": ["a", "zzz"]})
    assert json.loads(json.dumps(seg.predict(new, as_dict=True), allow_nan=False))["1"] is None
    both = seg.predict(new, with_rate=True, as_dict=True)
    assert json.loads(json.dumps(both, allow_nan=False))["1"] == {"node_id": None, "rate": None}


def test_plot_accepts_dollar_signs_in_categories(tmp_path):
    rng = np.random.default_rng(16)
    g = rng.choice(["$1_{ to $5^", "$5_{ to $9^"], 600)
    df = pd.DataFrame({"g": g, "y": _events(rng, np.where(g == g[0], .7, .1))})
    out = tmp_path / "tree.png"
    ChaidSegmenter("y", {"g": "nominal"}, positive_class=1).fit(df).plot(str(out))
    assert out.stat().st_size > 0


def test_non_string_column_names():
    rng = np.random.default_rng(17)
    x = rng.uniform(0, 10, 800)
    df = pd.DataFrame({0: x, 1: _events(rng, np.where(x > 5, .7, .1))})
    seg = ChaidSegmenter(1, {0: WIDTH}, positive_class=1).fit(df)
    assert len(seg.segments()) == 2
    assert seg.predict(df).notna().all()


# -- error messages ---------------------------------------------------------
def test_missing_columns_are_named():
    rng = np.random.default_rng(18)
    df = pd.DataFrame({"x": rng.uniform(0, 1, 100), "y": rng.integers(0, 2, 100)})
    with pytest.raises(KeyError, match="predictor 'nope' not found"):
        ChaidSegmenter("y", ["nope"], positive_class=1).fit(df)
    with pytest.raises(KeyError, match="weight 'nope' not found"):
        ChaidSegmenter("y", {"x": WIDTH}, positive_class=1, weight="nope").fit(df)
    seg = ChaidSegmenter("y", {"x": WIDTH}, positive_class=1).fit(df)
    with pytest.raises(KeyError, match="'x'.*not found"):
        seg.predict(df[["y"]])


def test_text_target_without_positive_class_explains_itself():
    df = pd.DataFrame({"x": np.arange(100.0), "y": ["yes", "no"] * 50})
    with pytest.raises(ValueError, match="positive_class"):
        ChaidSegmenter("y", {"x": WIDTH}).fit(df)


def test_numeric_binning_of_text_names_the_column():
    df = pd.DataFrame({"x": ["low", "high"] * 50, "y": [0, 1] * 50})
    with pytest.raises(ValueError, match="'x'"):
        ChaidSegmenter("y", {"x": WIDTH}, positive_class=1).fit(df)


def test_model_predictions_raises_for_continuous_targets():
    tree = CHAID.Tree.from_numpy(np.array([[1], [2]] * 20), np.arange(40.0),
                                 dep_variable_type="continuous")
    with pytest.raises(ValueError):
        tree.model_predictions()


def test_import_does_not_warn_about_graph_packages():
    code = ("import sys; sys.modules['graphviz'] = None\n"
            "import warnings; warnings.simplefilter('error', UserWarning)\n"
            "import chaid_segmenter")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT_FOLDER, check=True)


def test_render_without_graph_packages_says_what_to_install(monkeypatch):
    tree = CHAID.Tree.from_numpy(np.array([[1], [2]] * 5), np.array([1, 2] * 5))
    monkeypatch.setitem(type(tree).render.__globals__["Graph"].render.__globals__, "Digraph", None)
    with pytest.raises(ImportError, match=r"chaid-segmenter\[graph\]"):
        tree.render("unused")
