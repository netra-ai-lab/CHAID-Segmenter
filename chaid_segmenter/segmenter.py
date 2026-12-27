"""High-level CHAID segmentation built on top of the in-repo ``CHAID`` package.

``ChaidSegmenter`` auto-bins continuous predictors, builds a CHAID tree, and
exposes the terminal nodes as interpretable *segments* with an event rate /
mean, population, population share and lift -- e.g.

    AGE < 25 AND region = Phnom Penh AND bank = ABA -> rate 60%, pop 10%
"""
from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

with warnings.catch_warnings():
    # CHAID warns on import when the packages for its own graph are missing.
    # Nothing here uses that graph, and rendering it names what to install.
    warnings.filterwarnings("ignore", message="Imports of optional packages")
    from CHAID import ContinuousColumn, NominalColumn, OrdinalColumn, Tree

from . import metrics, rules
from .binning import PassthroughNominal, _to_float, make_binner


def _objects(series):
    """The values as Python objects, so that ints, dates and strings keep their
    own type next to each other and in the labels."""
    return series.astype(object).to_numpy()


def _is_numeric(series):
    return (pd.api.types.is_numeric_dtype(series)
            and not pd.api.types.is_bool_dtype(series))


@dataclass
class Segment:
    """A terminal segment of the tree."""

    node_id: int
    description: str
    population: float
    population_pct: float
    rate: float
    lift: float
    rules: List[dict] = field(default_factory=list)

    def __repr__(self):
        return "Segment(node={}, rate={:.4g}, pop_pct={:.2%}, {!r})".format(
            self.node_id, self.rate, self.population_pct, self.description
        )


class ChaidSegmenter:
    """Fit a CHAID segmentation tree with automatic predictor binning.

    Parameters
    ----------
    target : str
        Name of the KPI/target column.
    predictors : dict, list, or None
        How to use the predictors. One of:

        * ``dict`` -- ``{column: spec}`` where ``spec`` is a binning spec dict, a
          method string (e.g. ``"nominal"``), or ``None``/``"auto"`` to infer the
          method from the column dtype. Methods: ``target``, ``equal_width``,
          ``equal_frequency``, ``manual``, ``nominal``
          (see :func:`chaid_segmenter.binning.make_binner`).
        * ``list`` -- column names; each method is inferred from its dtype.
        * ``None`` -- auto-select every column except the target/weight, dropping
          constant columns and high-cardinality text columns
          (``max_nominal_cardinality``).

        Inferred numeric columns use ``default_numeric_method``; non-numeric
        columns become ``nominal``. The resolved mapping is available as
        ``segmenter.resolved_predictors`` after ``fit``.
    positive_class : optional
        The event value of a binary target (e.g. ``1``). When given, the tree is
        categorical and node ``rate`` is ``P(target == positive_class)``. When
        ``None`` the target is treated as continuous and ``rate`` is the mean.
        Rows with a missing target (or weight) are left out, with a warning.
    default_numeric_method : str
        Binning method used for auto-inferred numeric predictors
        (``target``, ``equal_frequency`` or ``equal_width``). Default ``target``.
    default_bins : int
        Bin count for auto-inferred numeric predictors (``max_bins`` for
        ``target``, otherwise ``bins``). Default ``5``.
    max_nominal_cardinality : int
        In full-auto mode (``predictors=None``), non-numeric columns with more
        than this many distinct values are skipped (IDs, names, free text).
    max_depth, min_child_node_size, min_parent_node_size, alpha_merge,
    split_threshold, max_splits, weight :
        Passed through to ``CHAID.Tree``. Node-size args accept fractions in
        ``(0, 1)``. ``min_parent_node_size`` defaults to ``min_child_node_size``.
    """

    def __init__(self, target, predictors=None, positive_class=None, max_depth=3,
                 min_child_node_size=30, min_parent_node_size=None,
                 alpha_merge=0.05, split_threshold=0, max_splits=None, weight=None,
                 default_numeric_method="target", default_bins=5,
                 max_nominal_cardinality=20):
        self.target = target
        self.predictors = predictors
        self.positive_class = positive_class
        self.mode = "binary" if positive_class is not None else "continuous"
        self.default_numeric_method = default_numeric_method
        self.default_bins = default_bins
        self.max_nominal_cardinality = max_nominal_cardinality
        self.max_depth = max_depth
        self.min_child_node_size = min_child_node_size
        self.min_parent_node_size = min_parent_node_size
        self.alpha_merge = alpha_merge
        self.split_threshold = split_threshold
        self.max_splits = max_splits
        self.weight = weight

        self.resolved_predictors: Optional[Dict[str, object]] = None
        self.binners: Dict[str, object] = {}
        self.var_types: Dict[str, str] = {}
        self.tree: Optional[Tree] = None
        self.root_total = None
        self.overall_rate = None
        self._terminals: List[tuple] = []

    # -- construction helpers --------------------------------------------
    @property
    def _weighted(self):
        return self.weight is not None

    def _effective_min_parent(self):
        if self.min_parent_node_size is None:
            return self.min_child_node_size
        return self.min_parent_node_size

    def _numeric_default_spec(self):
        method = self.default_numeric_method
        if method == "target":
            return {"method": "target", "max_bins": self.default_bins}
        if method in ("equal_width", "equal_frequency"):
            return {"method": method, "bins": self.default_bins}
        raise ValueError(
            "default_numeric_method must be 'target', 'equal_frequency' or "
            "'equal_width', got {!r}".format(method)
        )

    def _infer_spec(self, df, col):
        series = df[col]
        if _is_numeric(series):
            return self._numeric_default_spec()
        # A high-cardinality categorical (e.g. a member/institution ID) is grouped
        # by the target rather than left as hundreds of nominal categories.
        if series.nunique(dropna=True) > self.max_nominal_cardinality:
            return {"method": "target", "max_bins": 8}
        return {"method": "nominal"}

    def _resolve_predictors(self, df):
        """Turn ``predictors`` (dict / list / None) into a concrete spec map."""
        reserved = {self.target}
        if self.weight is not None:
            reserved.add(self.weight)

        if isinstance(self.predictors, (dict, list, tuple, set)):
            for col in self.predictors:
                if col not in df.columns:
                    raise KeyError("predictor {!r} not found in DataFrame.".format(col))

        spec_map = {}
        if self.predictors is None:
            for col in df.columns:
                if col in reserved:
                    continue
                series = df[col]
                if series.nunique(dropna=True) <= 1:
                    warnings.warn(
                        "Auto-predictors: skipping constant/all-missing column "
                        "{!r}.".format(col), stacklevel=2)
                    continue
                if not _is_numeric(series) and series.nunique(dropna=True) > self.max_nominal_cardinality:
                    warnings.warn(
                        "Auto-predictors: skipping high-cardinality column {!r} "
                        "({} distinct > max_nominal_cardinality={}).".format(
                            col, series.nunique(dropna=True), self.max_nominal_cardinality),
                        stacklevel=2)
                    continue
                spec_map[col] = self._infer_spec(df, col)
        elif isinstance(self.predictors, dict):
            for col, spec in self.predictors.items():
                if col in reserved:
                    warnings.warn(
                        "Ignoring predictor {!r}: it is the target/weight column."
                        .format(col), stacklevel=2)
                    continue
                spec_map[col] = self._infer_spec(df, col) if spec in (None, "auto") else spec
        elif isinstance(self.predictors, (list, tuple, set)):
            for col in self.predictors:
                if col in reserved:
                    warnings.warn(
                        "Ignoring predictor {!r}: it is the target/weight column."
                        .format(col), stacklevel=2)
                    continue
                spec_map[col] = self._infer_spec(df, col)
        else:
            raise TypeError(
                "predictors must be a dict, a list of column names, or None; "
                "got {}".format(type(self.predictors).__name__))

        if not spec_map:
            raise ValueError("No usable predictors were resolved.")
        return spec_map

    # -- fitting ----------------------------------------------------------
    def _usable_rows(self, df):
        """Drop the rows that have no target or no weight, and say so."""
        columns = [self.target] + ([self.weight] if self._weighted else [])
        keep = df[columns].notna().all(axis=1).to_numpy()
        if not keep.any():
            raise ValueError("No row has a value in {}.".format(
                " and ".join(repr(c) for c in columns)))
        if not keep.all():
            warnings.warn(
                "Leaving out {} of {} rows with no value in {}.".format(
                    int((~keep).sum()), len(df), " or ".join(repr(c) for c in columns)),
                stacklevel=3)
            df = df[keep]
        return df

    def _weights(self, df):
        if not self._weighted:
            return None
        weights = _to_float(df[self.weight], self.weight)
        if not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError(
                "weight {!r} has negative or infinite values.".format(self.weight))
        if weights.sum() == 0:
            raise ValueError("weight {!r} adds up to zero.".format(self.weight))
        return weights

    def _continuous_target(self, df):
        try:
            values = _to_float(df[self.target], self.target)
        except ValueError as exc:
            raise ValueError(
                "target {!r} is not numeric. Set positive_class to the value that "
                "counts as the event.".format(self.target)) from exc
        if not np.isfinite(values).all():
            raise ValueError("target {!r} has infinite values.".format(self.target))
        return values

    def fit(self, df):
        """Fit binners and build the CHAID tree from a pandas DataFrame."""
        if self.target not in df.columns:
            raise KeyError("target {!r} not found in DataFrame.".format(self.target))
        if self._weighted and self.weight not in df.columns:
            raise KeyError("weight {!r} not found in DataFrame.".format(self.weight))
        df = self._usable_rows(df)
        weights = self._weights(df)
        if self.mode == "binary":
            uniques = pd.unique(df[self.target].dropna())
            if self.positive_class not in set(uniques):
                raise ValueError(
                    "positive_class {!r} is not a value of target {!r}; "
                    "observed values: {}".format(
                        self.positive_class, self.target, list(uniques)
                    )
                )

            target_vals = _objects(df[self.target])
            observed = NominalColumn(target_vals, weights=weights)
        else:
            target_vals = self._continuous_target(df)
            observed = ContinuousColumn(target_vals, weights=weights)

        self.resolved_predictors = self._resolve_predictors(df)

        columns = []
        self.binners, self.var_types = {}, {}
        for col, spec in self.resolved_predictors.items():
            binner = make_binner(
                spec, name=col, mode=self.mode, positive_class=self.positive_class,
                is_numeric=_is_numeric(df[col]),
            )
            if isinstance(binner, PassthroughNominal):
                n_cats = df[col].nunique(dropna=True)
                if n_cats > 30:
                    warnings.warn(
                        "predictor {!r} is nominal with {} categories; CHAID will be "
                        "slow and the splits unwieldy. Use {{'method': 'target'}} to "
                        "group it by the target rate.".format(col, n_cats),
                        stacklevel=2)
                columns.append(NominalColumn(_objects(df[col]), name=col))
                self.var_types[col] = "nominal"
            else:
                codes = binner.fit(df[col], target_vals).transform(df[col])
                # a bin can be empty, here or further down the tree, and must
                # not stop the bins on either side of it from merging
                columns.append(OrdinalColumn(codes, name=col, bridge_gaps=True))
                self.var_types[col] = "ordinal"
            self.binners[col] = binner

        # weighted chi-square divides empty cells by themselves on purpose
        with np.errstate(divide="ignore", invalid="ignore"):
            self.tree = Tree(columns, observed, {
                "alpha_merge": self.alpha_merge,
                "max_depth": self.max_depth,
                "min_parent_node_size": self._effective_min_parent(),
                "min_child_node_size": self.min_child_node_size,
                "split_threshold": self.split_threshold,
                "max_splits": self.max_splits,
            })
            _ = self.tree.tree_store  # force build

        root = self.tree.tree_store[0]
        self.root_total = metrics.node_population(root, weighted=self._weighted)
        self.overall_rate = metrics.node_rate(root, self.mode, self.positive_class)
        if self.mode == "continuous" and abs(self.overall_rate) < 1e-12 * root.members["s.t.d"]:
            self.overall_rate = 0.0  # zero up to rounding, so lift is undefined
        self._terminals = [
            (node.node_id, self.tree.classification_rules(node)[0]["rules"])
            for node in self.tree if node.is_terminal
        ]
        return self

    # -- outputs ----------------------------------------------------------
    def _require_fit(self):
        if self.tree is None:
            raise RuntimeError("Call fit() before requesting segments.")

    def segments(self, sort_by_rate=True, as_dict=False):
        """Return one :class:`Segment` per terminal node.

        With ``as_dict=True``, returns a list of plain (JSON-serializable)
        dicts instead of ``Segment`` objects.
        """
        self._require_fit()
        out = []
        for node in self.tree:
            if not node.is_terminal:
                continue
            r = self.tree.classification_rules(node)[0]["rules"]
            description, structured = rules.describe_rules(r, self.binners)
            stats = metrics.node_stats(
                node, self.root_total, self.overall_rate, self.mode,
                self.positive_class, weighted=self._weighted,
            )
            out.append(Segment(
                node_id=node.node_id, description=description, rules=structured,
                **stats,
            ))
        if sort_by_rate:
            out.sort(key=lambda s: (np.isnan(s.rate), -s.rate))
        if as_dict:
            return [metrics.none_if_nan(asdict(s)) for s in out]
        return out

    def summary(self, sort_by_rate=True, as_dict=False):
        """Return a tidy summary of the segments, best rate first.

        Returns a ``pandas.DataFrame`` by default, or a list of plain
        (JSON-serializable) dicts -- one per segment -- with ``as_dict=True``.
        """
        segs = self.segments(sort_by_rate=sort_by_rate)
        records = [
            {
                "node_id": s.node_id,
                "description": s.description,
                "population": s.population,
                "population_pct": s.population_pct,
                "rate": s.rate,
                "lift": s.lift,
            }
            for s in segs
        ]
        if as_dict:
            return [metrics.none_if_nan(r) for r in records]
        return pd.DataFrame(records)

    @property
    def segment_rates(self):
        """Map terminal ``node_id`` -> rate."""
        return {s.node_id: s.rate for s in self.segments(sort_by_rate=False)}

    # -- prediction -------------------------------------------------------
    def _transform_frame(self, df):
        absent = [col for col in self.binners if col not in df.columns]
        if absent:
            raise KeyError("predictor column(s) {} not found in DataFrame.".format(
                ", ".join(repr(c) for c in absent)))
        out = {}
        for col, binner in self.binners.items():
            if isinstance(binner, PassthroughNominal):
                out[col] = _objects(df[col])
            else:
                out[col] = binner.transform(df[col])
        return pd.DataFrame(out, index=df.index)

    def _rule_mask(self, work_df, rule_list):
        mask = pd.Series(True, index=work_df.index)
        for rule in rule_list:
            var, data = rule["variable"], rule["data"]
            series = work_df[var]
            has_missing = any(rules.is_missing(c) for c in data)
            if self.var_types.get(var) == "ordinal":
                values = [float(c) for c in data if not rules.is_missing(c)]
            else:
                values = [c for c in data if not rules.is_missing(c)]
            m = series.isin(values)
            if has_missing:
                m = m | series.isna()
            mask &= m
        return mask

    def predict(self, df, with_rate=False, as_dict=False):
        """Assign each row of ``df`` to a terminal segment.

        Returns a ``Series`` of terminal ``node_id`` (``<NA>`` if a row matches
        no segment, e.g. an unseen category). With ``with_rate=True`` returns a
        DataFrame adding the segment ``rate``. With ``as_dict=True``, returns a
        plain (JSON-serializable) dict keyed by the input ``df``'s index --
        ``{index: node_id}``, or ``{index: {"node_id": ..., "rate": ...}}``
        when combined with ``with_rate=True`` -- instead of a Series/DataFrame.
        A row without a segment gets ``None``.
        """
        self._require_fit()
        if as_dict and not df.index.is_unique:
            raise ValueError("as_dict=True needs a unique index: rows would be lost.")
        work_df = self._transform_frame(df)
        node_ids = pd.Series(pd.NA, index=df.index, dtype="object")
        for node_id, rule_list in self._terminals:
            mask = self._rule_mask(work_df, rule_list)
            node_ids[mask & node_ids.isna()] = node_id
        node_ids = node_ids.astype("Int64")
        if not with_rate:
            if as_dict:
                return {i: None if pd.isna(v) else int(v) for i, v in node_ids.items()}
            return node_ids
        rate_map = self.segment_rates
        out = pd.DataFrame({"node_id": node_ids}, index=df.index)
        out["rate"] = node_ids.map(rate_map).astype(float)
        if as_dict:
            return {
                i: {"node_id": None, "rate": None} if pd.isna(node_id)
                else {"node_id": int(node_id), "rate": float(rate)}
                for i, node_id, rate in zip(out.index, out["node_id"], out["rate"])
            }
        return out

    # -- visualisation ----------------------------------------------------
    def plot(self, path=None, **kwargs):
        """Render the tree to a static matplotlib figure (see TreePlotter)."""
        self._require_fit()
        from .plotting import TreePlotter

        return TreePlotter(self).render(path=path, **kwargs)

    def tree_frame(self, as_dict=False):
        """All tree nodes (not just terminals) as a tidy ``DataFrame``.

        One row per node with its split/branch info, population, rate, lift
        and layout position (``x``, ``y``) -- the same data ``plot()`` draws,
        for building a custom plot or graph of the tree. With ``as_dict=True``,
        returns a list of plain (JSON-serializable) dicts instead.
        """
        self._require_fit()
        from .export import build_node_records

        records = build_node_records(self)
        if as_dict:
            return [metrics.none_if_nan(r) for r in records]
        return pd.DataFrame(records)

    def tree_dict(self):
        """The tree as a nested ``dict`` (root -> ``children`` -> ...).

        Same per-node fields as :meth:`tree_frame`, for hierarchical /
        JSON-based plotting libraries (D3, Plotly treemap, NetworkX, etc.).
        """
        self._require_fit()
        from .export import build_node_tree

        return build_node_tree(self)

    # -- loaders ----------------------------------------------------------
    @classmethod
    def from_csv(cls, path, target, predictors=None, *, read_csv_kwargs=None,
                 **segmenter_kwargs):
        """Read a CSV into a DataFrame, then construct and ``fit``."""
        df = pd.read_csv(path, **(read_csv_kwargs or {}))
        seg = cls(target=target, predictors=predictors, **segmenter_kwargs)
        return seg.fit(df)

    @classmethod
    def from_parquet(cls, path, target, predictors=None, *, read_parquet_kwargs=None,
                     **segmenter_kwargs):
        """Read a Parquet file into a DataFrame, then construct and ``fit``."""
        try:
            df = pd.read_parquet(path, **(read_parquet_kwargs or {}))
        except ImportError as exc:  # pragma: no cover - exercised via message
            raise ImportError(
                "Reading Parquet needs a parquet engine. Install it with "
                "`pip install 'chaid-segmenter[parquet]'` or `pip install pyarrow`."
            ) from exc
        seg = cls(target=target, predictors=predictors, **segmenter_kwargs)
        return seg.fit(df)
