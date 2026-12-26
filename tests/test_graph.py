"""
Testing module for the class Graph
"""
import os
import shutil

import numpy as np
import pytest
from setup_tests import CHAID


@pytest.mark.skipif(shutil.which("dot") is None, reason="needs the Graphviz `dot` program")
def test_graph_is_created_properly(tmp_path):
    """
    Test that the graph is created correctly
    """
    for module in ("plotly", "colorlover", "graphviz", "kaleido"):
        pytest.importorskip(module)
    arr = np.array(([1] * 5) + ([2] * 5))
    ndarr = np.array(([1, 2, 3] * 5) + ([2, 2, 3] * 5)).reshape(10, 3)
    tree = CHAID.Tree.from_numpy(ndarr, arr, min_child_node_size=0)

    output_path = str(tmp_path / "artifacts")

    tree.render(path=output_path, view=False)

    # assert that a png is created
    assert os.path.exists(output_path + ".png")

    # assert that a digraph is created
    assert os.path.exists(output_path)
