"""Raw tree structure export -- for building a custom plot/graph.

Assembles the same per-node data :class:`~chaid_segmenter.plotting.TreePlotter`
computes internally (labels, rate, population, layout position) but returns it
as plain data instead of a rendered figure, so it can be fed into any charting
library (Plotly, Graphviz, D3, NetworkX, ...).
"""
from __future__ import annotations

from . import metrics, rules
from .layout import compute_layout


def build_node_records(segmenter):
    """Return one ``dict`` per tree node (internal and terminal).

    Each record has: ``node_id``, ``parent_id``, ``depth``, ``is_terminal``,
    ``split_variable`` (the variable this node splits on, ``None`` for
    terminals), ``branch_variable``/``branch_label``/``branch_rule`` (the
    condition on the edge coming *into* this node from its parent, all
    ``None`` for the root), ``population``, ``population_pct``, ``rate``,
    ``lift``, ``x``, ``y`` and ``children`` (list of child ``node_id``).
    """
    tree = segmenter.tree
    nodes = {n.node_id: n for n in tree}
    layout = compute_layout(tree)
    pos = layout["pos"]
    children = layout["children"]
    depth = layout["depth"]

    records = []
    for nid, node in nodes.items():
        stats = metrics.node_stats(
            node, segmenter.root_total, segmenter.overall_rate, segmenter.mode,
            segmenter.positive_class, weighted=segmenter._weighted,
        )

        branch_variable = branch_label = branch_rule = None
        if node.parent is not None:
            parent = nodes[node.parent]
            branch_variable = parent.split_variable
            binner = segmenter.binners.get(branch_variable)
            branch_label = rules.render_predicate(branch_variable, node.choices, binner)
            branch_rule = {"variable": branch_variable, "label": branch_label,
                            "data": list(node.choices)}

        x, y = pos[nid]
        records.append({
            "node_id": nid,
            "parent_id": node.parent,
            "depth": depth[nid],
            "is_terminal": node.is_terminal,
            "split_variable": node.split_variable,
            "branch_variable": branch_variable,
            "branch_label": branch_label,
            "branch_rule": branch_rule,
            "population": stats["population"],
            "population_pct": stats["population_pct"],
            "rate": stats["rate"],
            "lift": stats["lift"],
            "x": x,
            "y": y,
            "children": list(children.get(nid, [])),
        })

    records.sort(key=lambda r: r["node_id"])
    return records


def build_node_tree(segmenter):
    """Return the tree as a nested ``dict`` (root -> ``children`` -> ...).

    Same fields as :func:`build_node_records`, except ``children`` holds
    nested child dicts instead of ids, and there is no top-level
    ``parent_id``/``children``-as-ids list -- this shape is meant for
    hierarchical/JSON-based plotting libraries (D3, Plotly treemap, etc.).
    """
    by_id = {r["node_id"]: metrics.none_if_nan(r) for r in build_node_records(segmenter)}
    root_id = next(nid for nid, r in by_id.items() if r["parent_id"] is None)

    def _nest(nid):
        record = dict(by_id[nid])
        record["children"] = [_nest(cid) for cid in by_id[nid]["children"]]
        return record

    return _nest(root_id)
