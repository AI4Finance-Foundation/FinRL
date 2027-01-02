from __future__ import annotations

import os

import pytest

from finrl.meta.data_processors.func import remove_all_files


def test_remove_all_files_does_not_invoke_shell(monkeypatch, tmp_path):
    def fail_system(_cmd):
        raise AssertionError("os.system should not be called")

    monkeypatch.setattr(os, "system", fail_system)

    target = tmp_path / "run data"
    target.mkdir()
    (target / "AAPL.csv").write_text("date,close\n2025-01-02,100\n")
    (target / ".cache").write_text("meta\n")
    (target / "~AAPL 2025.csv").write_text("temp\n")

    remove_all_files(1, str(target))

    assert os.listdir(target) == []


def test_remove_all_files_blocks_command_injection_in_path_and_filename(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)

    dir_marker = tmp_path / "injected_dir_marker"
    dir_target = tmp_path / "data; touch injected_dir_marker #"
    dir_target.mkdir()
    (dir_target / "AAPL.csv").write_text("date,close\n2025-01-02,100\n")

    remove_all_files(1, str(dir_target))

    assert not dir_marker.exists()
    assert os.listdir(dir_target) == []

    file_marker = tmp_path / "injected_file_marker"
    local_target = tmp_path / "local_data"
    local_target.mkdir()
    (local_target / "AAPL.csv").write_text("date,close\n2025-01-02,100\n")
    (local_target / "~tmp; touch injected_file_marker #").write_text("temp\n")

    remove_all_files(0, str(local_target))

    assert not file_marker.exists()
    assert os.listdir(local_target) == ["AAPL.csv"]


def test_remove_all_files_handles_spaces_in_relative_path(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    target = tmp_path / "run data"
    target.mkdir()
    (target / "AAPL.csv").write_text("date,close\n2025-01-02,100\n")
    (target / "~AAPL 2025.csv").write_text("temp\n")
    (target / ".cache").write_text("meta\n")

    remove_all_files(1, "run data")

    assert os.listdir(target) == []


def test_remove_all_files_preserves_symlink_targets_and_skips_subdirs(tmp_path):
    external_dir = tmp_path / "external"
    external_dir.mkdir()
    external_file = external_dir / "keep.csv"
    external_file.write_text("date,close\n2025-01-02,100\n")

    target = tmp_path / "data"
    target.mkdir()
    (target / "link_file.csv").symlink_to(external_file)
    (target / "link_dir").symlink_to(external_dir)
    (target / "dangling_link").symlink_to(tmp_path / "missing.csv")

    remove_all_files(1, str(target))

    assert os.listdir(target) == []
    assert external_file.exists()
    assert (external_dir / "keep.csv").exists()

    (target / "nested_subdir").mkdir()
    with pytest.raises(AssertionError):
        remove_all_files(1, str(target))
    assert os.listdir(target) == ["nested_subdir"]


def test_remove_all_files_assertions_and_messages(capsys, tmp_path):
    target = tmp_path / "local"
    target.mkdir()

    with pytest.raises(AssertionError):
        remove_all_files(2, str(target))
    capsys.readouterr()

    with pytest.raises(AssertionError):
        remove_all_files(0, str(target))
    assert "There is not data." in capsys.readouterr().out

    (target / "~temp.csv").write_text("temp\n")
    with pytest.raises(AssertionError):
        remove_all_files(0, str(target))
    assert "There is not data." in capsys.readouterr().out
    assert os.listdir(target) == []

    (target / "AAPL.csv").write_text("date,close\n2025-01-02,100\n")
    (target / "~AAPL.csv").write_text("temp\n")
    remove_all_files(0, str(target))
    assert os.listdir(target) == ["AAPL.csv"]
    assert "Right." in capsys.readouterr().out
