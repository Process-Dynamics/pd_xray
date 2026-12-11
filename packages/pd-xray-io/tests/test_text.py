from pathlib import Path

import pytest

from pd_xray.io import UnsupportedFormatError, read_text


def test_read_text(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_bytes("µm\n".encode() + b"\xff")
    assert read_text(tmp_path / "a.md").text == "µm\n�"
    (tmp_path / "big.log").write_text("x" * 10)
    content = read_text(tmp_path / "big.log", limit=4)
    assert (content.text, content.truncated) == ("xxxx", True)
    assert read_text(tmp_path / "big.log", limit=10).truncated is False
    (tmp_path / "bin.txt").write_bytes(b"ab\0c")
    with pytest.raises(UnsupportedFormatError, match="binary"):
        read_text(tmp_path / "bin.txt")
