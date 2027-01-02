from __future__ import annotations

from unittest.mock import patch

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pandas as pd

from finrl.plot import plot_result
from finrl.plot import plot_return

EXPECTED_PALETTE = [
    "black",
    "red",
    "green",
    "blue",
    "cyan",
    "magenta",
    "yellow",
    "aliceblue",
    "coral",
    "darksalmon",
    "firebrick",
    "honeydew",
]


def _make_result(num_strategies: int) -> pd.DataFrame:
    dates = [f"2024-01-{day:02d}" for day in range(1, 6)]
    data = {"date": dates}
    for idx in range(num_strategies):
        data[f"strategy_{idx}"] = [100.0 + idx + 0.5 * day for day in range(5)]
    return pd.DataFrame(data)


def test_plot_result_preserves_palette_up_to_twelve_strategies(tmp_path):
    df = _make_result(12)
    out = tmp_path / "twelve.png"

    try:
        with patch("matplotlib.pyplot.show"):
            plot_result(df, "date", savefig_filename=str(out))
        ax = plt.gca()
        colors = [mcolors.to_hex(line.get_color()) for line in ax.lines]
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
    finally:
        plt.close("all")

    assert out.exists()
    assert len(colors) == 12
    assert colors == [mcolors.to_hex(c) for c in EXPECTED_PALETTE]
    assert labels == [f"strategy_{idx}" for idx in range(12)]


def test_plot_result_cycles_colors_above_twelve_strategies(tmp_path):
    df = _make_result(15)
    out = tmp_path / "fifteen.png"

    try:
        with patch("matplotlib.pyplot.show"):
            plot_result(df, "date", savefig_filename=str(out))
        ax = plt.gca()
        colors = [mcolors.to_hex(line.get_color()) for line in ax.lines]
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
    finally:
        plt.close("all")

    expected = [mcolors.to_hex(c) for c in EXPECTED_PALETTE]
    assert out.exists()
    assert len(colors) == 15
    assert colors == expected + expected[:3]
    assert labels == [f"strategy_{idx}" for idx in range(15)]


def test_plot_return_cycles_colors_above_twelve_strategies(tmp_path):
    df = _make_result(15)
    out = tmp_path / "return_fifteen.png"

    try:
        with patch("matplotlib.pyplot.show"):
            plot_return(
                df,
                "date",
                True,
                savefig_filename=str(out),
                if_transfer_date=False,
            )
        ax = plt.gca()
        colors = [mcolors.to_hex(line.get_color()) for line in ax.lines]
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
    finally:
        plt.close("all")

    expected = [mcolors.to_hex(c) for c in EXPECTED_PALETTE]
    assert out.exists()
    assert len(colors) == 15
    assert colors == expected + expected[:3]
    assert labels == [f"strategy_{idx}" for idx in range(15)]
