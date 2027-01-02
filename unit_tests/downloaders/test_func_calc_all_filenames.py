from __future__ import annotations

from pathlib import Path

from finrl.meta.data_processors.func import calc_all_filenames
from finrl.meta.data_processors.func import calc_stocknames
from finrl.meta.data_processors.processor_joinquant import JoinQuantEngineer


def test_calc_all_filenames_keeps_csvs_under_hash_and_tilde_parent_dirs(tmp_path):
    hash_dir = tmp_path / "exp#1" / "data"
    hash_dir.mkdir(parents=True)
    for name in ("MSFT.csv", "000612.XSHE.csv", "AAPL.csv"):
        (hash_dir / name).write_text("date,close\n2025-01-02,100\n")

    found_hash = calc_all_filenames(str(hash_dir))
    assert [Path(p).name for p in found_hash] == [
        "000612.XSHE.csv",
        "AAPL.csv",
        "MSFT.csv",
    ]
    assert all(p.startswith(str(hash_dir.resolve())) for p in found_hash)
    assert calc_stocknames(str(hash_dir)) == ["000612.XSHE", "AAPL", "MSFT"]

    tilde_dir = tmp_path / "backup~1" / "data"
    tilde_dir.mkdir(parents=True)
    for name in ("MSFT.csv", "AAPL.csv"):
        (tilde_dir / name).write_text("date,close\n2025-01-02,100\n")

    found_tilde = calc_all_filenames(str(tilde_dir))
    assert [Path(p).name for p in found_tilde] == ["AAPL.csv", "MSFT.csv"]
    assert calc_stocknames(str(tilde_dir)) == ["AAPL", "MSFT"]


def test_calc_all_filenames_requires_csv_suffix_and_filters_temp_basenames(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for name in (
        "AAPL.csv",
        "MSFT.csv",
        "AAPL.csv.bak",
        "AAPL.csv.tmp",
        "AAPL.csv.gz",
        "AAPL.csv2",
        "#AAPL.csv#",
        "~AAPL.csv",
        "AAPL.csv~",
        "notes.txt",
    ):
        (data_dir / name).write_text("date,close\n2025-01-02,100\n")

    found = calc_all_filenames(str(data_dir))
    assert [Path(p).name for p in found] == ["AAPL.csv", "MSFT.csv"]
    assert calc_stocknames(str(data_dir)) == ["AAPL", "MSFT"]


def test_joinquant_read_data_from_csv_ignores_backup_suffix_and_hash_parent(tmp_path):
    data_dir = tmp_path / "jq#run" / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "AAPL.csv").write_text("date,close\n2025-01-02,100.0\n")
    (data_dir / "AAPL.csv.bak").write_text("date,close,extra\n2025-01-02,100.0,1,2,3\n")
    (data_dir / "~AAPL.csv").write_text("date,close\n2025-01-02,999.0\n")

    eng = JoinQuantEngineer()
    eng.calc_trade_days_by_joinquant = lambda _start, _end: ["2025-01-02"]

    datasets = eng.read_data_from_csv(str(data_dir), "2025-01-02", "2025-01-02")

    assert len(datasets) == 1
    assert datasets[0]["close"].tolist() == [100.0]
