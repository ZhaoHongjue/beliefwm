"""Tests for :mod:`beliefwm.data.jsonl`."""

from __future__ import annotations

from pathlib import Path

import pytest

from beliefwm.data.jsonl import read_jsonl, read_raw_files, write_jsonl


def test_round_trip_keeps_unicode(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "rows.jsonl"
    rows: list[dict[str, object]] = [{"text": "caf\u00e9 \u2019"}, {"n": 1}]
    assert write_jsonl(path, rows) == 2
    assert "caf\u00e9 \u2019" in path.read_text(encoding="utf-8")
    assert list(read_jsonl(path)) == rows
    assert not list(tmp_path.glob("sub/.*"))


@pytest.mark.parametrize("bad_line", ["{broken", "[1, 2]"])
def test_strict_read_rejects_bad_lines(tmp_path: Path, bad_line: str) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n\n' + bad_line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=":3 "):
        list(read_jsonl(path))


def test_raw_read_skips_bad_lines(tmp_path: Path) -> None:
    first, second = tmp_path / "1.jsonl", tmp_path / "2.jsonl"
    first.write_text('{"a": 1}\n{broken\n[1]\n', encoding="utf-8")
    second.write_text('{"a": 2}\n', encoding="utf-8")
    assert list(read_raw_files([first, second])) == [{"a": 1}, {"a": 2}]
