#!/usr/bin/env python3
"""Open a terminal that is ready to use pd_xray (its conda environment active).

    python3 run.py                  # picks the pd_xray environment (asks if there are several)
    python3 run.py --name pd-xray   # a given environment

Set pd_xray up first with `python3 install.py`. Type `exit` to leave the pd_xray terminal.
"""

from __future__ import annotations

import argparse
import os
import sys

import _setup_common as ui


def pick(environments: list[ui.Environment], name: str | None) -> ui.Environment:
    if name:
        for env in environments:
            if env.name == name:
                return env
        names = ", ".join(env.name for env in environments)
        raise ui.SetupError(f"There is no pd_xray environment called '{name}'. Found: {names}.")
    if len(environments) == 1:
        return environments[0]
    finished = [i for i, env in enumerate(environments) if env.marker is not None]
    width = max(len(env.name) for env in environments)
    labels = [f"{ui.bold(env.name.ljust(width))}  {ui.dim(env.kind)}" for env in environments]
    return environments[ui.choose("Which pd_xray environment?", labels, finished[0] if finished else 0)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--name", help="the environment to open")
    args = parser.parse_args()

    ui.banner("pd_xray", "Opening a terminal ready to use pd_xray")
    conda = ui.find_conda()
    if conda is None:
        ui.warn("conda is not installed, so pd_xray is not set up on this computer.")
        print(f"\n  Set it up with:  {ui.command('python3 install.py')}\n")
        sys.exit(1)
    environments = ui.pd_xray_environments(conda)
    if not environments:
        ui.box("No pd_xray environment found", [("", "pd_xray is not set up on this computer yet.")], colour="33")
        print(f"\n  Set it up with:  {ui.command('python3 install.py')}\n")
        sys.exit(1)

    env = pick(environments, args.name)
    marker = env.marker or {}
    if env.marker is None:
        ui.warn(f"'{env.name}' was not set up by install.py, or its setup did not finish.")
        ui.note(f"If something does not work, run: python3 install.py --name {env.name}")
    reconstruction = marker.get("reconstruction")
    rows = [
        ("Environment", ui.bold(env.name)),
        ("Type", env.kind),
        ("GPU reconstruction", "unknown" if reconstruction is None else ("yes" if reconstruction else "no")),
        ("Folder", ui.dim(str(env.prefix))),
        ("", ""),
        ("", ui.bold("Commands to try:")),
    ]
    commands = [("pd-xray serve --root /path/to/data", "the web app, in your browser")]
    if (env.prefix / "bin" / "jupyter-lab").exists() or (env.prefix / "Scripts" / "jupyter-lab.exe").exists():
        commands.append(("jupyter lab", "notebooks"))
    if reconstruction:
        commands.append(("pd-xray-tomo --help", "reconstruct a tomography series"))
    commands.append(("exit", "leave the pd_xray terminal"))
    width = max(len(text) for text, _ in commands)
    rows += [("", f"{ui.command(text.ljust(width))}  {ui.dim(meaning)}") for text, meaning in commands]
    ui.box("pd_xray is ready", rows, colour="32")

    if os.environ.get("CONDA_DEFAULT_ENV") == env.name:
        ui.ok(f"'{env.name}' is already active in this terminal.\n")
        return
    if not ui.open_shell(conda, env.name):
        print(f"\n  Start it with:  {ui.command(f'conda activate {env.name}')}\n")


if __name__ == "__main__":
    try:
        main()
    except ui.SetupError as error:
        ui.fail(str(error))
        sys.exit(1)
    except KeyboardInterrupt:
        print()
        sys.exit(130)
