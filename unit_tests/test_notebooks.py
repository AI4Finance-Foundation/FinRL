"""Regression tests for Jupyter notebook metadata compatibility."""

from __future__ import annotations

import json
from pathlib import Path

NOTEBOOK_PATH = (
    Path(__file__).parents[1] / "examples" / "FinRL_PortfolioOptimizationEnv_Demo.ipynb"
)


def test_portfolio_optimization_demo_notebook_has_valid_widget_metadata() -> None:
    """Ensure metadata.widgets does not omit the required 'state' key (issue #1338)."""
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    assert isinstance(notebook.get("cells"), list)
    assert isinstance(notebook.get("metadata"), dict)
    assert notebook.get("nbformat", 0) >= 4

    widgets = notebook["metadata"].get("widgets")
    if widgets is not None:
        assert isinstance(widgets, dict)
        for mime_type, payload in widgets.items():
            assert isinstance(payload, dict), f"{mime_type} must be a mapping"
            assert isinstance(
                payload.get("state"), dict
            ), f"metadata.widgets[{mime_type!r}] is missing a 'state' dict"
    else:
        for idx, cell in enumerate(notebook["cells"]):
            for output in cell.get("outputs", []):
                data = output.get("data", {})
                assert (
                    "application/vnd.jupyter.widget-view+json" not in data
                ), f"Cell {idx} has widget-view output without metadata.widgets"
