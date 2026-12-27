# CHAID Segmenter

Population segments from a CHAID tree. `chaid_segmenter/` is this project's code. `CHAID/` is a
modified copy of Rambatino/CHAID (Apache 2.0).

## Commands

```bash
pip install -e ".[segmenter-target,parquet,graph,test]"
pytest                          # Tree.render's test is skipped without the Graphviz `dot` program
python examples/dpd_segmentation.py
python assets/make_figures.py   # redraws the README figures; pass a folder with Kantumruy Pro .ttf files
```

## Rules

- When you change a file in `CHAID/`, keep the "Modified from" line at the top and list the file in
  `NOTICE`. The Apache licence requires it.
- The version is in both `pyproject.toml` and `chaid_segmenter/__init__.py`. Change both.
- Push a release to GitHub before or together with PyPI. 1.0.1 and 2.0.0 were only on PyPI, and had
  to be restored from the published source package.
- The README follows the Netra Lab kit and is also the PyPI page, so links and images are absolute
  URLs. Output shown in it is copied from a real run.
- Every fixed bug gets a test in `tests/test_regressions.py`.

## Decisions and pitfalls

- Continuous splits compare means with an F-test. Don't go back to Bartlett's or Levene's test: they
  compare variances.
- With weights, the F-test is weighted least squares. Never multiply the target by the weight.
- Bin codes are ordinal, so only neighbouring bins merge. The segmenter sets `bridge_gaps=True` so
  that an empty bin doesn't stop its neighbours from merging.
- `min_child_node_size` counts rows for a weighted continuous target, and weight for a binary one.
- optbinning is optional, but `target` is the default numeric method and needs it. CI also runs
  without it.
- `graph` pins `plotly<7` and `kaleido<1`, because newer versions need Chrome to export images.
- File names must be valid on Windows: no colons.
