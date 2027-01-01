from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from finrl.meta.data_processors.processor_yahoofinance import YahooFinanceProcessor

SAMPLE_TABLE_HTML = """
<html><body><table>
<tr><th>Date</th><th>Open</th><th>High</th><th>Low</th><th>Close</th><th>Adj Close</th><th>Volume</th></tr>
<tr><td>Jan 03, 2024</td><td>101.0</td><td>102.0</td><td>100.0</td><td>101.5</td><td>101.5</td><td>1,000</td></tr>
<tr><td>Jan 02, 2024</td><td>100.0</td><td>101.0</td><td>99.0</td><td>100.5</td><td>100.5</td><td>2,000</td></tr>
</table></body></html>
"""


def _patch_browser(monkeypatch, html: str, error=None):
    drivers = []

    def make_driver(*args, **kwargs):
        driver = MagicMock()
        driver.page_source = html
        driver.get.side_effect = error
        drivers.append(driver)
        return driver

    monkeypatch.setattr(
        "finrl.meta.data_processors.processor_yahoofinance.webdriver.Chrome",
        make_driver,
    )
    monkeypatch.setattr(
        "finrl.meta.data_processors.processor_yahoofinance.ChromeDriverManager.install",
        lambda self: "/usr/bin/chromedriver",
    )
    monkeypatch.setattr(
        "finrl.meta.data_processors.processor_yahoofinance.time.sleep",
        lambda _seconds: None,
    )
    return drivers


def test_fetch_stock_data_quits_webdriver_on_success(monkeypatch):
    drivers = _patch_browser(monkeypatch, SAMPLE_TABLE_HTML)
    processor = YahooFinanceProcessor()
    p1 = processor.date_to_unix("2024-01-01")
    p2 = processor.date_to_unix("2024-01-05")

    df = processor.fetch_stock_data("AAPL", p1, p2)

    assert len(drivers) == 1
    drivers[0].quit.assert_called_once()
    assert df["tic"].tolist() == ["AAPL", "AAPL"]
    assert df["close"].tolist() == [100.5, 101.5]


def test_fetch_stock_data_quits_webdriver_when_table_missing(monkeypatch):
    drivers = _patch_browser(monkeypatch, "<html><body>No table</body></html>")
    processor = YahooFinanceProcessor()
    p1 = processor.date_to_unix("2024-01-01")
    p2 = processor.date_to_unix("2024-01-05")

    with pytest.raises(Exception, match="No table found"):
        processor.fetch_stock_data("AAPL", p1, p2)

    assert len(drivers) == 1
    drivers[0].quit.assert_called_once()


def test_scrap_data_quits_every_webdriver_instance(monkeypatch):
    drivers = _patch_browser(monkeypatch, SAMPLE_TABLE_HTML)
    processor = YahooFinanceProcessor()

    df = processor.scrap_data(["AAPL", "MSFT", "GOOG"], "2024-01-01", "2024-01-05")

    assert len(drivers) == 3
    assert all(driver.quit.call_count == 1 for driver in drivers)
    assert len(df) == 6
    assert df["tic"].tolist() == [
        "AAPL",
        "GOOG",
        "MSFT",
        "AAPL",
        "GOOG",
        "MSFT",
    ]


def test_fetch_stock_data_quits_webdriver_on_navigation_error(monkeypatch):
    drivers = _patch_browser(monkeypatch, "", TimeoutError("navigation"))
    with pytest.raises(TimeoutError, match="navigation"):
        YahooFinanceProcessor().fetch_stock_data("AAPL", 0, 1)
    drivers[0].quit.assert_called_once()
