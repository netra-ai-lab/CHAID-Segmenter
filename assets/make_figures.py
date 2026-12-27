"""Redraw the README figures from the example loan book.

    python assets/make_figures.py [font_dir]

Writes segment-ranking.png and segment-map.png next to this file. The published ones use the
Kantumruy Pro font: pass a folder with its .ttf files, or matplotlib's own font is used.
"""
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "examples")]

from chaid_segmenter import ChaidSegmenter  # noqa: E402
from dpd_segmentation import make_loan_book  # noqa: E402

# Netra brand colours. Orange marks groups above the overall rate; grey is context.
ORANGE, GREY, TINT = "#e75f1b", "#aaa6a1", "#f3f1ef"
INK, MUTED = "#1c1917", "#736e69"


def setup_fonts(font_dir=None):
    if font_dir:
        for path in Path(font_dir).glob("*.ttf"):
            font_manager.fontManager.addfont(str(path))
    installed = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = "Kantumruy Pro" if "Kantumruy Pro" in installed else "DejaVu Sans"
    plt.rcParams.update({"text.color": INK, "font.size": 11, "savefig.dpi": 200})


def fit():
    return ChaidSegmenter(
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


def plain(label):
    """``age in [24.9859, 66.5531)`` -> ``Age 25 to 67``. Limits are rounded to whole numbers."""
    label = re.sub(r"\d+\.\d+", lambda m: "{:.0f}".format(float(m.group())), label)
    label = re.sub(r" in \[(\S+), (\S+)\)", r" \1 to \2", label)
    label = re.sub(r" in \{(.+)\}", lambda m: " " + m.group(1).replace(", ", " or "), label)
    label = label.replace(" = ", " ").replace(" < ", " under ")
    label = re.sub(r" >= (\S+)", r" \1+", label)
    return label[0].upper() + label[1:]


def read_tree(seg):
    """Nodes by id, each with its children, plain label and path of labels from the root."""
    nodes = {n["node_id"]: dict(n, children=[]) for n in seg.tree_frame(as_dict=True)}
    for node in nodes.values():
        parent = nodes.get(node["parent_id"])
        if parent:
            parent["children"].append(node)
            node["label"] = plain(node["branch_label"])
    root = next(n for n in nodes.values() if n["parent_id"] is None)

    def walk(node, path):
        node["path"] = path
        for child in node["children"]:
            walk(child, path + [child["label"]])

    walk(root, [])
    return root, [n for n in nodes.values() if not n["children"]]


def canvas(width, height, title, subtitle):
    """A figure whose axes are in inches, so text and marks keep their sizes."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    ax.text(0.3, height - 0.42, title, fontsize=16, weight="bold", va="center")
    ax.text(0.3, height - 0.76, subtitle, fontsize=11, color=MUTED, va="center")
    return fig, ax


def legend(fig, ax, y):
    dots = [Line2D([], [], marker="o", ls="", ms=8, mew=0, color=c, label=t)
            for c, t in ((ORANGE, "Above the overall rate"), (GREY, "Below the overall rate"))]
    ax.legend(handles=dots, loc="center left", bbox_to_anchor=(0.3, y), bbox_transform=ax.transData,
              ncol=2, frameon=False, fontsize=10, borderpad=0, borderaxespad=0, handlelength=0.8, handletextpad=0.5, columnspacing=1.6)


def draw_ranking(root, leaves, out):
    leaves = sorted(leaves, key=lambda n: -n["rate"])
    row, x0, bar_width, x_share = 0.44, 4.55, 4.3, 10.2
    height = 2.0 + row * len(leaves)
    fig, ax = canvas(10.5, height, "Which loans are most likely to fall 90 days behind?",
                     "Share of loans 90+ days late in each segment the tree found")
    scale = bar_width / leaves[0]["rate"]
    top = height - 1.8
    legend(fig, ax, height - 1.12)
    ax.text(x_share, top + 0.12, "Share of all loans", fontsize=10, color=MUTED, ha="right", va="center")
    for i, leaf in enumerate(leaves):
        y = top - row * (i + 0.65)
        above = leaf["rate"] > root["rate"]
        ax.text(x0 - 0.18, y, "  ·  ".join(leaf["path"]), ha="right", va="center_baseline", fontsize=11)
        ax.add_patch(Rectangle((x0, y - 0.12), leaf["rate"] * scale, 0.24, fc=ORANGE if above else GREY, lw=0))
        ax.text(x0 + leaf["rate"] * scale + 0.08, y, "{:.1%}".format(leaf["rate"]), va="center_baseline",
                fontsize=11, weight="bold" if i == 0 else "normal",
                bbox=dict(fc="white", ec="none", pad=1.2), zorder=4)
        ax.text(x_share, y, "{:.1%}".format(leaf["population_pct"]), ha="right", va="center_baseline",
                fontsize=11, color=MUTED)
    x = x0 + root["rate"] * scale
    ax.plot([x, x], [top - row * len(leaves) - 0.08, top], color=MUTED, lw=1.3, ls=(0, (5, 3)), zorder=3)
    ax.text(x, top + 0.12, "Overall {:.1%}".format(root["rate"]), ha="center", va="center", fontsize=10, color=MUTED)
    fig.savefig(out)
    plt.close(fig)


def draw_map(root, leaves, out):
    x0, width, base, tall = 1.05, 9.15, 1.75, 2.9
    fig, ax = canvas(10.5, 6.3, "Where the risk sits in the loan book",
                     "Column width is the share of all loans, height is the share 90+ days late, "
                     "so area is the number of late loans")
    legend(fig, ax, 5.18)
    scale = tall / max(n["rate"] for n in leaves)
    gap = 0.014  # half of the white gap between neighbours

    def place(node, x, level):
        """Draw a node's split cell and, for a segment, its column. Return its width."""
        w = node["population_pct"] * width
        if level:
            y = base - 0.12 - 0.46 * level
            name = node["label"].split(" ", 1)[1]
            size = 9.5 if w > 1 else 8.5 if w > 0.5 else 7
            ax.add_patch(Rectangle((x + gap, y), w - 2 * gap, 0.42, fc=TINT, lw=0))
            ax.text(x + w / 2, y + 0.2, name if w > 1 else name.replace(" or ", "\nor "), ha="center",
                    va="center", fontsize=size, linespacing=1.0)
            names[level] = node["label"].split(" ", 1)[0]
        if not node["children"]:
            h = node["rate"] * scale
            above = node["rate"] > root["rate"]
            ax.add_patch(Rectangle((x + gap, base), w - 2 * gap, h, fc=ORANGE if above else GREY, lw=0))
            hits_line = h < root["rate"] * scale < h + 0.25  # then the value goes inside the column
            ax.text(x + w / 2, base + h + (-0.13 if hits_line else 0.11), "{:.0%}".format(node["rate"]),
                    ha="center", va="center", fontsize=10.5, zorder=4)
        for child in node["children"]:
            x += place(child, x, level + 1)
        return w

    names = {}
    place(root, x0, 0)
    for level, name in names.items():
        ax.text(x0 - 0.12, base - 0.12 - 0.46 * level + 0.2, name, ha="right", va="center", fontsize=10.5, color=MUTED)
    y = base + root["rate"] * scale
    ax.plot([x0, x0 + width], [y, y], color=MUTED, lw=1.3, ls=(0, (5, 3)), zorder=3)
    ax.text(x0 - 0.12, y, "Overall\n{:.1%}".format(root["rate"]), ha="right", va="center", fontsize=10, color=MUTED)
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    setup_fonts(sys.argv[1] if len(sys.argv) > 1 else None)
    tree_root, segments = read_tree(fit())
    draw_ranking(tree_root, segments, HERE / "segment-ranking.png")
    draw_map(tree_root, segments, HERE / "segment-map.png")
