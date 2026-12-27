"""Redraw assets/segmentation-tree.png, the figure in the README.

    python assets/make_figure.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]

from chaid_segmenter import ChaidSegmenter  # noqa: E402
from dpd_segmentation import make_loan_book  # noqa: E402

seg = ChaidSegmenter(
    target="dpd90",
    positive_class=1,
    predictors={
        "age": {"method": "target", "max_bins": 4},
        "income": {"method": "equal_width", "bins": 4},
        "tenure": {"method": "equal_frequency", "bins": 4},
        "score": {"method": "manual", "edges": [550, 650, 750]},
        "region": "nominal",
        "bank": "nominal",
    },
    min_child_node_size=0.02,
).fit(make_loan_book())
# Netra brand colours: light orange, orange, maroon.
seg.plot(ROOT / "assets" / "segmentation-tree.png", cmap="blend:#fbd5bd,#e75f1b,#4f2724")
