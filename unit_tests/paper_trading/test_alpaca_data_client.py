"""Regression test for the market data client of the Alpaca paper trading classes.

``get_state`` used to build ``AlpacaProcessor(api=...)``. The processor has no
``api`` option, so every live step stopped with a ``TypeError``.

The source is read instead of imported, for the reason given in
``test_alpaca_orders.py``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

META = Path(__file__).parents[2] / "finrl" / "meta"


def _parse(path):
    return ast.parse((META / path).read_text(encoding="utf-8"))


def _accepted_options():
    """The option names ``AlpacaProcessor.__init__`` takes."""
    tree = _parse("data_processors/processor_alpaca.py")
    init = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    return {argument.arg for argument in init.args.args} - {"self"}


@pytest.mark.parametrize(
    "path",
    ["paper_trading/alpaca.py", "env_stock_trading/env_stock_papertrading.py"],
)
def test_data_client_only_gets_options_it_takes(path):
    calls = [
        node
        for node in ast.walk(_parse(path))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "AlpacaProcessor"
    ]

    assert calls
    for call in calls:
        assert {keyword.arg for keyword in call.keywords} <= _accepted_options()
