"""Reading text files (txt, log, CSV, JSON, Markdown, …), locally or from a `FileStore`, optionally only their start."""

from dataclasses import dataclass
from pathlib import Path

from pd_xray.io.formats import FileStore, UnsupportedFormatError

_SNIFF = 8192  # bytes checked for binary content


@dataclass(frozen=True)
class TextContent:
    """A text file's content.

    Attributes:
        text: Decoded as UTF-8; invalid bytes become U+FFFD.
        truncated: True if the file is longer than the `limit` read.
    """

    text: str
    truncated: bool


def read_text(path: str | Path, storage: FileStore | None = None, limit: int | None = None) -> TextContent:
    """Read a text file as UTF-8.

    Args:
        path: Local file path, or a path in `storage`.
        storage: Read the file from here instead of the local disk.
        limit: Read at most this many bytes (the rest is not fetched); None: all.

    Raises:
        UnsupportedFormatError: If the file holds binary data (a NUL byte in its first 8 KB).
    """
    with Path(path).open("rb") if storage is None else storage.open(str(path)) as file:
        data = file.read() if limit is None else file.read(limit + 1)
    if b"\0" in data[:_SNIFF]:
        raise UnsupportedFormatError(f"{Path(path).name} is not a text file (it contains binary data).")
    truncated = limit is not None and len(data) > limit
    return TextContent(data[:limit].decode("utf-8", errors="replace"), truncated)
