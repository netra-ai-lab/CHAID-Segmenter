<div align="center">
  <img src="https://raw.githubusercontent.com/netra-ai-lab/CHAID-Segmenter/main/assets/netra-logo.png" height="64" alt="Netra Lab" />
</div>

<hr>

<p align="center">
  <a href="https://github.com/netra-ai-lab/CHAID-Segmenter"><b>GitHub</b></a> |
  <a href="https://pypi.org/project/chaid-segmenter/"><b>PyPI</b></a> |
  <a href="https://github.com/netra-ai-lab/CHAID-Segmenter/blob/main/examples/dpd_segmentation.py"><b>Example</b></a> |
  <a href="https://github.com/netra-ai-lab/CHAID-Segmenter/blob/main/CHANGELOG.md"><b>Changelog</b></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-e75f1b?labelColor=4f2724&logo=python&logoColor=f5efe5" alt="Python 3.9+" />
  <img src="https://img.shields.io/badge/Targets-binary%20%7C%20continuous-e75f1b?labelColor=4f2724" alt="Binary and continuous targets" />
  <img src="https://img.shields.io/badge/License-Apache%202.0-e75f1b?labelColor=4f2724" alt="Apache 2.0 license" />
</p>

<h2>
<p align="center">
  CHAID Segmenter: Readable Population Segments from a Table
</p>
</h2>

<p align="center">
  Give it a target and some predictors. It returns the groups with the highest and lowest rates, each described by a plain rule.
</p>

## 1. Overview

CHAID Segmenter answers questions like "which customers are most likely to fall 90 days behind on a loan?". It bins your numeric columns, grows a [CHAID](https://en.wikipedia.org/wiki/CHAID) decision tree, and turns each end of the tree into a segment you can read:

> **age < 24.9859 AND score < 550**: 48.3% rate, 6.6% of the population, 1.99x the overall rate

```
table -> bin numeric columns -> CHAID tree -> segments (rule, rate, population, lift) -> table / chart / JSON / predictions
```

<p align="center">
  <img src="https://raw.githubusercontent.com/netra-ai-lab/CHAID-Segmenter/main/assets/segment-ranking.png" width="900" alt="Bar chart of eight loan segments ranked by the share of loans 90 days late, from 48.3% for score under 550 and age under 25 down to 10.7%, against 24.3% overall" />
</p>
<p align="center"><i>Figure 1: The segments found in the synthetic loan book in <code>examples/dpd_segmentation.py</code>, highest rate first. Age limits are rounded.</i></p>

- **Automatic binning.** Supervised, equal width, equal frequency, or your own cut points, chosen per column.
- **Two kinds of target.** The rate of an event (binary) or the mean of a number (continuous).
- **Missing values.** They are kept as their own group, or merged with the group they behave like.
- **Weights.** An optional weight column is used in the tests, rates and populations.
- **Scoring.** The fitted bins and rules can be applied to new rows.

## 2. Quick start

```bash
pip install chaid-segmenter optbinning
```

This example makes its own data, so you can paste it as is:

```python
import numpy as np
import pandas as pd
from chaid_segmenter import ChaidSegmenter

rng = np.random.default_rng(0)
df = pd.DataFrame({
    "age": rng.integers(18, 70, 5000),
    "region": rng.choice(["North", "South", "East"], 5000),
})
risk = np.where((df["age"] < 30) & (df["region"] == "North"), 0.5, 0.1)
df["late"] = (rng.random(5000) < risk).astype(int)

seg = ChaidSegmenter(target="late", positive_class=1).fit(df)
print(seg.summary().to_string(index=False))
seg.plot("tree.png")
```

```
 node_id                            description  population  population_pct     rate     lift
       3          region = North AND age < 30.5       415.0          0.0830 0.465060 3.533892
       2 region in {East, South} AND age < 30.5       829.0          0.1658 0.106152 0.806626
       4                            age >= 30.5      3756.0          0.7512 0.100373 0.762711
```

## 3. Install

| Command | What you get |
| :--- | :--- |
| `pip install chaid-segmenter optbinning` | The release on PyPI, with supervised binning |
| `pip install "chaid-segmenter[segmenter-target] @ git+https://github.com/netra-ai-lab/CHAID-Segmenter.git"` | The current code from GitHub |
| `pip install -e ".[segmenter-target,parquet,test]"` | A checkout, for development |

It needs Python 3.9 or newer. The CHAID engine is included, so don't install the separate `CHAID` package next to it: both use the import name `CHAID`.

The extras below work when you install from GitHub. The 2.0.0 release on PyPI was published without them, so install the packages by name there.

| Extra | Installs | Needed for |
| :--- | :--- | :--- |
| `segmenter-target` | optbinning | `method="target"`, which is also the default for numeric columns you don't configure |
| `parquet` | pyarrow | `ChaidSegmenter.from_parquet` |
| `graph` | graphviz, plotly, colorlover, kaleido | `CHAID.Tree.render`, the engine's own chart. Also needs the [Graphviz](https://graphviz.org/download/) program. `seg.plot` doesn't need any of this. |

Without optbinning, set `default_numeric_method="equal_frequency"`, or give each numeric column a method.

## 4. Usage

The outputs in this section come from the synthetic loan book in [`examples/dpd_segmentation.py`](https://github.com/netra-ai-lab/CHAID-Segmenter/blob/main/examples/dpd_segmentation.py), saved as `loan_book.csv`. Running that script prints the summary and draws the tree.

```python
import pandas as pd
from chaid_segmenter import ChaidSegmenter

df = pd.read_csv("loan_book.csv")   # age, income, tenure, score, region, bank, dpd90

seg = ChaidSegmenter(
    target="dpd90",
    positive_class=1,
    predictors={
        "age":    {"method": "target", "max_bins": 4},
        "income": {"method": "equal_width", "bins": 4},
        "tenure": {"method": "equal_frequency", "bins": 4},
        "score":  {"method": "manual", "edges": [550, 650, 750]},
        "region": "nominal",
        "bank":   "nominal",
    },
    max_depth=3,
    min_child_node_size=0.02,       # at least 2% of the rows in every group
).fit(df)
```

You can also load and fit in one call. `from_parquet` works the same way.

```python
seg = ChaidSegmenter.from_csv("loan_book.csv", "dpd90", ["age", "score", "bank"], positive_class=1)
```

### 4.1 Read the segments

`seg.summary()` returns a DataFrame with one row per segment, highest rate first. The example script formats it like this:

```
 node_id                                                           description population population_pct  rate  lift
       2                                         age < 24.9859 AND score < 550        530           6.6% 48.3% 1.99x
       8                         bank = ABA AND age < 24.9859 AND score >= 550        188           2.4% 41.5% 1.71x
       4                         bank = ABA AND age >= 24.9859 AND score < 550      1,043          13.0% 37.9% 1.56x
       9             bank in {ACLEDA, Wing} AND age < 24.9859 AND score >= 550        410           5.1% 30.0% 1.24x
       5             bank in {ACLEDA, Wing} AND age >= 24.9859 AND score < 550      2,107          26.3% 25.1% 1.03x
      11             bank = ABA AND age in [24.9859, 66.5531) AND score >= 550      1,167          14.6% 22.4% 0.92x
      13                                       age >= 66.5531 AND score >= 550        282           3.5% 20.9% 0.86x
      12 bank in {ACLEDA, Wing} AND age in [24.9859, 66.5531) AND score >= 550      2,273          28.4% 10.7% 0.44x
```

`seg.segments()` returns the same as `Segment` objects, with `node_id`, `description`, `rate`, `population`, `population_pct`, `lift` and `rules`.

The same segments, drawn by size:

<p align="center">
  <img src="https://raw.githubusercontent.com/netra-ai-lab/CHAID-Segmenter/main/assets/segment-map.png" width="900" alt="Column chart where each segment's width is its share of loans and its height is its late rate, with the score, age and bank splits shown underneath" />
</p>
<p align="center"><i>Figure 2: Read the rows under the columns from top to bottom to follow the splits. Loans with a score under 550 are 46% of the book but 61% of the late loans.</i></p>

### 4.2 Score new rows

```python
seg.predict(df.head(), with_rate=True)
```

```
   node_id      rate
0       11  0.223650
1        4  0.378715
2       12  0.106907
3        5  0.250593
4        4  0.378715
```

A row that fits no segment, for example because of a category the tree never saw, gets `<NA>`.

### 4.3 Draw it, or draw your own

`seg.plot("tree.png")` draws the tree as boxes and branches. It accepts `figsize`, `cmap`, `dpi`, `node_fontsize`, `branch_fontsize` and `max_branch_categories`.

Figures 1 and 2 are custom charts made from `seg.tree_frame()`. The code is in [`assets/make_figures.py`](https://github.com/netra-ai-lab/CHAID-Segmenter/blob/main/assets/make_figures.py).

For your own chart, `seg.tree_frame()` returns every node as a DataFrame row, and `seg.tree_dict()` returns the tree as nested dicts, ready for `json.dumps`. Both include the position (`x`, `y`) of each node. Some of the columns:

```python
seg.tree_frame()[["node_id", "parent_id", "split_variable", "branch_label", "population", "rate", "children"]].head(4)
```

```
   node_id  parent_id split_variable    branch_label  population      rate children
0        0        NaN          score             NaN      8000.0  0.242875   [1, 6]
1        1        0.0            age     score < 550      3680.0  0.320380   [2, 3]
2        2        1.0            NaN   age < 24.9859       530.0  0.483019       []
3        3        1.0           bank  age >= 24.9859      3150.0  0.293016   [4, 5]
```

`segments`, `summary`, `predict` and `tree_frame` also take `as_dict=True`, which returns plain Python values with `None` where a number is undefined.

### 4.4 Choose the predictors

| `predictors=` | What happens |
| :--- | :--- |
| `{"age": {"method": "target"}, "region": "nominal"}` | You choose the method for each column. `"auto"` leaves one column to be inferred. |
| `["age", "score", "region"]` | The method is inferred from each column's type. |
| left out | Every column except the target and weight is used. Constant columns, and text columns with more than `max_nominal_cardinality` values, are skipped. |

After `fit`, `seg.resolved_predictors` shows what was chosen.

| `method` | Options | What it does |
| :--- | :--- | :--- |
| `target` | `max_bins`, `categorical` | Picks cut points that separate the target best, using [optbinning](https://github.com/guillermo-navas-palencia/optbinning). Also groups columns with many categories by their rate. |
| `equal_width` | `bins` | Intervals of the same width |
| `equal_frequency` | `bins` | Intervals with about the same number of rows |
| `manual` | `edges` | Your own cut points |
| `nominal` | | Categories, used as they are |

Only neighbouring bins can merge, so a numeric rule is always one range, such as `age < 25` or `age in [25, 40)`.

**IDs with many values.** A member or branch code with hundreds of values is slow and unreadable as `nominal`. Use `"MEMBER_ID": "target"` to group the codes by rate. If the codes are stored as numbers, they would be binned as numbers, so convert them to text or use `{"method": "target", "categorical": True}`.

### 4.5 Settings

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `target` | | The column to explain |
| `predictors` | `None` | See above |
| `positive_class` | `None` | The event value of a binary target, such as `1`. Leave it out for a continuous target. |
| `default_numeric_method` | `"target"` | Method for numeric columns that are inferred |
| `default_bins` | `5` | Number of bins for those columns |
| `max_nominal_cardinality` | `20` | A text column with more values is grouped by rate if you list it, and skipped if you don't |
| `max_depth` | `3` | How many splits deep the tree can go |
| `min_child_node_size` | `30` | Smallest group a split may create. A value between 0 and 1 is a share of the data. |
| `min_parent_node_size` | `None` | Smallest group that may be split. Defaults to `min_child_node_size`. |
| `alpha_merge` | `0.05` | Groups whose difference has a higher p-value than this are merged |
| `split_threshold` | `0` | Surrogate split threshold, passed to the engine |
| `max_splits` | `None` | Most groups one split may create |
| `weight` | `None` | Column with row weights |

### 4.6 How the tree is grown

At each node, CHAID merges the groups of each predictor that don't differ significantly, then splits on the predictor with the strongest link to the target. It uses a chi-squared test for a binary target and an F-test on the group means (one-way ANOVA) for a continuous one. With weights, the F-test is a weighted least squares test.

`rate` is the event rate or the mean of the target, and `lift` is that value divided by the overall one.

The engine can be used directly with `from CHAID import Tree`, for example to print `classification_rules()`.

### 4.7 Tests

```bash
pip install -e ".[segmenter-target,parquet,test]"
pytest
```

## 5. Limitations

- **Segments describe, they don't explain.** A rule shows where the rate is high, not why. The rates come from the rows used for fitting, so check important segments on data you held out.
- **Small segments are uncertain.** The output has no confidence intervals. Raise `min_child_node_size` if you need steadier rates.
- **Rows without a target or weight are left out**, with a warning that says how many.
- **Dates are treated as categories.** Convert them to a number, such as days since a start date, to bin them.
- **Lift needs a positive average.** It is undefined when the overall mean is zero, and has no useful meaning when it is negative.
- **Weights and group size.** For a continuous target, `min_child_node_size` counts rows. For a binary target, it counts weight.
- **Many categories are slow.** Use `target` instead of `nominal` for columns with more than a few dozen values.

## 6. Licensing

CHAID Segmenter is under the [Apache License 2.0](https://github.com/netra-ai-lab/CHAID-Segmenter/blob/main/LICENSE.txt).

The `CHAID/` folder is a modified copy of [CHAID](https://github.com/Rambatino/CHAID) by Mark Ramotowski, Richard Fitzgerald and contributors, under the same licence. [NOTICE](https://github.com/netra-ai-lab/CHAID-Segmenter/blob/main/NOTICE) names the changed files. The `chaid_segmenter/` folder is original to this project.
