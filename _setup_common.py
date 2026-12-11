"""Shared by install.py and run.py: coloured terminal output, questions, conda lookup and pd_xray environments.

Standard library only (runs on the system Python before any environment exists). Colours turn off when the output is
not a terminal, or with NO_COLOR set.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent
MARKER = Path("etc") / "pd-xray-setup.json"  # inside an environment, written once install.py has finished

INTERACTIVE = sys.stdin.isatty() and sys.stdout.isatty()
COLOUR = sys.stdout.isatty() and "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb"
UNICODE = (sys.stdout.encoding or "").lower().replace("-", "") == "utf8"
if os.name == "nt":
    os.system("")  # turns on colour codes in the Windows console

OK, FAIL, WARN, ARROW = ("✓", "✗", "!", "➜") if UNICODE else ("+", "x", "!", ">")
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏" if UNICODE else "|/-\\"
ANSI = re.compile(r"\x1b\[[0-9;]*m")


class SetupError(Exception):
    """A step failed; the message says what to do."""


# --- text --------------------------------------------------------------------------------------------------------


def paint(text: str, code: str) -> str:
    return f"\x1b[{code}m{text}\x1b[0m" if COLOUR else text


def bold(text: str) -> str:
    return paint(text, "1")


def dim(text: str) -> str:
    return paint(text, "2")


def red(text: str) -> str:
    return paint(text, "31")


def green(text: str) -> str:
    return paint(text, "32")


def yellow(text: str) -> str:
    return paint(text, "33")


def cyan(text: str) -> str:
    return paint(text, "36")


def command(text: str) -> str:
    """A command for the user to type."""
    return paint(text, "1;36")


def visible_len(text: str) -> int:
    return len(ANSI.sub("", text))


def banner(title: str, subtitle: str) -> None:
    width = max(len(title), len(subtitle)) + 4
    top, side, bottom = (
        ("╭" + "─" * width + "╮", "│", "╰" + "─" * width + "╯")
        if UNICODE
        else ("+" + "-" * width + "+", "|", "+" + "-" * width + "+")
    )
    print()
    print(cyan(top))
    print(cyan(side) + "  " + bold(title.ljust(width - 2)) + cyan(side))
    print(cyan(side) + "  " + dim(subtitle.ljust(width - 2)) + cyan(side))
    print(cyan(bottom))


def section(text: str) -> None:
    print("\n" + bold(cyan(f"{ARROW} {text}")), flush=True)


def ok(text: str) -> None:
    print(f"  {green(OK)} {text}", flush=True)


def warn(text: str) -> None:
    print(f"  {yellow(WARN)} {yellow(text)}", flush=True)


def fail(text: str) -> None:
    print(f"  {red(FAIL)} {red(text)}", flush=True)


def note(text: str) -> None:
    print(f"    {dim(text)}", flush=True)


def box(title: str, rows: list[tuple[str, str]], colour: str = "36") -> None:
    """A titled box of `label  value` rows."""
    label_width = max((len(label) for label, _ in rows), default=0)
    lines = [f"{bold(label.ljust(label_width))}  {value}" if label else value for label, value in rows]
    width = max([visible_len(line) for line in lines] + [len(title) + 2]) + 2
    h, v, corners = ("─", "│", "╭╮╰╯") if UNICODE else ("-", "|", "++++")
    print()
    print(paint(f"{corners[0]}{h} {title} " + h * (width - len(title) - 3) + corners[1], colour))
    for line in lines:
        print(paint(v, colour) + " " + line + " " * (width - visible_len(line) - 1) + paint(v, colour))
    print(paint(corners[2] + h * width + corners[3], colour), flush=True)


def duration(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes} min {secs:02d} s" if minutes else f"{secs} s"


# --- questions ---------------------------------------------------------------------------------------------------


def ask_yes_no(question: str, default: bool) -> bool:
    """Ask a yes/no question; Enter takes the default. Without a terminal, the default is taken."""
    if not INTERACTIVE:
        return default
    hint = "[Y/n]" if default else "[y/N]"
    while True:
        answer = input(f"  {cyan('?')} {bold(question)} {dim(hint)} ").strip().lower()
        if not answer:
            return default
        if answer in ("y", "yes", "n", "no"):
            return answer.startswith("y")
        note("Please type y (yes) or n (no), or press Enter.")


def choose(question: str, options: list[str], default: int = 0) -> int:
    """Ask the user to pick one option by number; Enter takes the default. Without a terminal, the default."""
    if not INTERACTIVE:
        return default
    print(f"  {cyan('?')} {bold(question)}")
    for i, option in enumerate(options, 1):
        marker = green(f"{i})") if i - 1 == default else f"{i})"
        print(f"    {marker} {option}")
    while True:
        answer = input(f"    {dim(f'Number [{default + 1}]:')} ").strip()
        if not answer:
            return default
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return int(answer) - 1
        note(f"Please type a number from 1 to {len(options)}, or press Enter.")


# --- activity ----------------------------------------------------------------------------------------------------


class Spinner:
    """Shows `⠋ label  1 min 02 s  latest output line` while a step runs (a plain line without a terminal)."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.detail = ""
        self.start = time.monotonic()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self) -> Spinner:
        if sys.stdout.isatty():
            self._thread.start()
        else:
            print(f"  ... {self.label}", flush=True)
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()
            sys.stdout.write("\r\x1b[2K")
            sys.stdout.flush()

    def elapsed(self) -> float:
        return time.monotonic() - self.start

    def print(self, line: str) -> None:
        """Print a line above the spinner."""
        with self._lock:
            sys.stdout.write(("\r\x1b[2K" if sys.stdout.isatty() else "") + line + "\n")
            sys.stdout.flush()

    def _loop(self) -> None:
        frame = 0
        while not self._stop.wait(0.1):
            frame += 1
            head = f"  {SPINNER[frame % len(SPINNER)]} {self.label}  {duration(self.elapsed())}"
            room = shutil.get_terminal_size().columns - len(head) - 3
            detail = self.detail[: max(room, 0)] if room > 10 else ""
            with self._lock:
                sys.stdout.write("\r\x1b[2K" + cyan(head[:3]) + head[3:] + "  " + dim(detail))
                sys.stdout.flush()


# --- conda and environments --------------------------------------------------------------------------------------


def find_conda() -> str | None:
    candidates = [os.environ.get("CONDA_EXE", ""), shutil.which("conda") or ""]
    for root in ("miniforge3", "mambaforge", "miniconda3", "anaconda3"):
        candidates.append(str(Path.home() / root / "bin" / "conda"))
    candidates.append("/opt/conda/bin/conda")
    return next((c for c in candidates if c and Path(c).is_file()), None)


def conda_json(conda: str, *args: str) -> dict[str, Any]:
    result = subprocess.run([conda, *args, "--json"], capture_output=True, text=True)
    try:
        data: dict[str, Any] = json.loads(result.stdout)
        return data
    except json.JSONDecodeError as error:
        raise SetupError(f"`conda {' '.join(args)}` failed:\n{result.stderr.strip()}") from error


@dataclass
class Environment:
    """A conda environment with pd_xray installed."""

    name: str
    prefix: Path
    marker: dict[str, Any] | None  # install.py's record; None: set up by hand, or install.py did not finish

    @property
    def kind(self) -> str:
        if self.marker is None:
            return "set up by hand, or setup unfinished"
        return "developer" if self.marker.get("dev") else "standard"


def read_marker(prefix: Path) -> dict[str, Any] | None:
    try:
        data: dict[str, Any] = json.loads((prefix / MARKER).read_text())
        return data
    except (OSError, json.JSONDecodeError):
        return None


def pd_xray_environments(conda: str) -> list[Environment]:
    """Named conda environments that have pd_xray installed (by install.py, or by hand)."""
    found = []
    for path in conda_json(conda, "env", "list").get("envs", []):
        prefix = Path(path)
        if prefix.parent.name != "envs":
            continue  # the base environment
        marker = read_marker(prefix)
        packages = [*prefix.glob("lib/python3*/site-packages/pd_xray_core-*.dist-info"),
                    *prefix.glob("Lib/site-packages/pd_xray_core-*.dist-info")]  # fmt: skip
        if marker is not None or packages:
            found.append(Environment(prefix.name, prefix, marker))
    return found


def open_shell(conda: str, name: str) -> bool:
    """Replace this process by an interactive bash/zsh with the environment active; False if that isn't possible.

    A program can't activate conda in the terminal that started it, so this starts a new shell inside it: the user's
    own start-up file first, then `conda activate`. The temporary start-up file deletes itself. `exit` leaves it.
    """
    shell = os.environ.get("SHELL", "")
    kind = Path(shell).name
    if os.name != "posix" or kind not in ("bash", "zsh") or not INTERACTIVE:
        return False
    folder = tempfile.mkdtemp(prefix="pd-xray-shell-")
    activate = f'eval "$({shlex.quote(conda)} shell.{kind} hook)" && conda activate {shlex.quote(name)}'
    cleanup = f"rm -rf {shlex.quote(folder)}"
    if kind == "bash":
        rc = Path(folder) / "bashrc"
        rc.write_text(f"[ -f ~/.bashrc ] && . ~/.bashrc\n{activate}\n{cleanup}\n")
        argv, env = [shell, "--rcfile", str(rc), "-i"], dict(os.environ)
    else:  # zsh reads $ZDOTDIR/.zshrc: point it at ours, which loads the user's own files and then restores ZDOTDIR
        home = shlex.quote(os.environ.get("ZDOTDIR", str(Path.home())))
        (Path(folder) / ".zshrc").write_text(
            f'ZDOTDIR={home}\n[ -f "$ZDOTDIR/.zshenv" ] && . "$ZDOTDIR/.zshenv"\n'
            f'[ -f "$ZDOTDIR/.zshrc" ] && . "$ZDOTDIR/.zshrc"\n{activate}\n{cleanup}\n'
        )
        argv, env = [shell, "-i"], {**os.environ, "ZDOTDIR": folder}
    sys.stdout.flush()
    os.execve(shell, argv, env)
    return True  # not reached
