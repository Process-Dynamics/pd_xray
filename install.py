#!/usr/bin/env python3
"""Install or update pd_xray on this computer, as automatically as possible.

    python3 install.py              # asks what you need, then sets everything up
    python3 install.py --update     # after `git pull`
    python3 install.py --help       # all options (for scripts: --dev, --yes, ...)

Then open pd_xray with `python3 run.py`. Steps: find conda (or install Miniforge) → check the platform and NVIDIA GPU →
create or update the conda environment from environment.yml / environment-dev.yml, with CIL + ASTRA pinned to the
driver's CUDA version → build CIL from source where conda has none (e.g. aarch64 / DGX Spark) → check, including a
small GPU reconstruction. Running it again on a finished setup changes nothing unless you ask for an update.
Full output: ~/.cache/pd-xray/install.log.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import _setup_common as ui
from _setup_common import REPO, SetupError

CIL_VERSION = "26.0.0"
CIL_SOURCE = f"https://github.com/TomographicImaging/CIL/archive/refs/tags/v{CIL_VERSION}.tar.gz"
ASTRA = "astra-toolbox=2.5.0"
MATPLOTLIB = "matplotlib-base=3.11.2"  # imported by cil.processors
# CIL's runtime dependencies + its build tools, for building CIL from source (no Intel IPP: x86 only, optional).
CIL_SOURCE_DEPS = ["numba", "pywavelets", "tqdm", "packaging"]
CIL_BUILD_DEPS = ["cxx-compiler", "cmake", "ninja", "scikit-build-core", "setuptools-scm"]
MINIFORGE = "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-{system}-{machine}.sh"
LOG = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "pd-xray" / "install.log"


# --- running commands --------------------------------------------------------------------------------------------


class Runner:
    """Runs the long commands: all output to the log file; on screen a spinner with the latest line (every line with
    --verbose), and the end of the output if a command fails."""

    def __init__(self, verbose: bool) -> None:
        self.verbose = verbose
        LOG.parent.mkdir(parents=True, exist_ok=True)
        self.log = LOG.open("a")
        self.log.write(f"\n===== pd_xray install.py, {datetime.now().isoformat(timespec='seconds')}\n")

    def run(self, label: str, cmd: list[str], env: dict[str, str] | None = None, hint: str = "") -> None:
        self.log.write(f"\n$ {' '.join(cmd)}\n")
        self.log.flush()
        tail: list[str] = []
        with ui.Spinner(label) as spinner:
            process = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                errors="replace", env={**os.environ, **(env or {})},
            )  # fmt: skip
            assert process.stdout is not None
            for line in process.stdout:
                self.log.write(line)
                tail = (tail + [line.rstrip()])[-25:]
                if self.verbose:
                    spinner.print(ui.dim("    " + line.rstrip()))
                elif line.strip():
                    spinner.detail = line.strip()
            code = process.wait()
            self.log.flush()
        if code != 0:
            ui.fail(f"{label}: failed")
            for line in tail:
                print("    " + ui.dim(line))
            raise SetupError(f"{hint}\nFull output: {LOG}".strip())
        ui.ok(f"{label} {ui.dim('(' + ui.duration(spinner.elapsed()) + ')')}")


def in_env(conda: str, name: str, *args: str) -> list[str]:
    return [conda, "run", "--no-capture-output", "-n", name, *args]


def env_prefix(conda: str, name: str) -> Path | None:
    envs = map(Path, ui.conda_json(conda, "env", "list").get("envs", []))
    return next((prefix for prefix in envs if prefix.name == name and prefix.parent.name == "envs"), None)


# --- conda and this computer -------------------------------------------------------------------------------------


def install_miniforge(assume_yes: bool) -> str:
    system = platform.system()
    if system not in ("Linux", "Darwin"):
        raise SetupError(
            "conda was not found. Install Miniforge from https://conda-forge.org/download/, then run this again "
            "from the 'Miniforge Prompt'."
        )
    prefix = Path.home() / "miniforge3"
    ui.warn("conda was not found. pd_xray needs it to install its scientific libraries.")
    if not (assume_yes or ui.ask_yes_no(f"Install Miniforge (free, from conda-forge) into {prefix}?", True)):
        raise SetupError("conda is needed. Install Miniforge from https://conda-forge.org/download/ and run again.")
    url = MINIFORGE.format(system="MacOSX" if system == "Darwin" else "Linux", machine=platform.machine())
    runner = Runner(verbose=False)
    with tempfile.TemporaryDirectory() as folder:
        installer = Path(folder) / "miniforge.sh"
        runner.run("Downloading Miniforge", ["curl", "-fsSL", "-o", str(installer), url])
        runner.run("Installing Miniforge", ["bash", str(installer), "-b", "-p", str(prefix)])
    conda = str(prefix / "bin" / "conda")
    if assume_yes or ui.ask_yes_no("Let new terminals use conda (runs `conda init`)?", True):
        runner.run("Setting up conda for new terminals", [conda, "init"])
    return conda


def driver_cuda(details: dict[str, Any]) -> str | None:
    """CUDA version the NVIDIA driver supports ("13.0"), from conda's __cuda virtual package; None without one."""
    for name, version, *_ in details.get("virtual_pkgs", []):
        if name == "__cuda":
            return ".".join(version.split(".")[:2])
    return None


def gpu_names() -> list[str]:
    if not shutil.which("nvidia-smi"):
        return []
    result = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    return [line.strip() for line in result.stdout.splitlines() if line.strip()] if result.returncode == 0 else []


def cil_on_conda(conda: str) -> bool:
    """Whether the ccpi channel has a CIL build for this platform."""
    result = subprocess.run(
        [conda, "search", "--json", "--override-channels", "-c", "ccpi", "-c", "conda-forge", f"cil={CIL_VERSION}"],
        capture_output=True, text=True,
    )  # fmt: skip
    try:
        return bool(json.loads(result.stdout).get("cil"))
    except (json.JSONDecodeError, AttributeError):
        return False


def installed_cil(conda: str, name: str) -> str | None:
    result = subprocess.run(
        [conda, "run", "-n", name, "python", "-c", "import cil; print(cil.__version__)"], capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else None


# --- environment file --------------------------------------------------------------------------------------------


def environment_spec(base: Path, extra: list[str], ccpi_channel: bool) -> str:
    """The environment file with reconstruction packages added and package paths made absolute.

    The base file's own CIL/ASTRA lines (x86 dev file) are dropped: this script decides them for this computer.
    """
    lines: list[str] = []
    for line in base.read_text().splitlines():
        item = line.split("#")[0].strip()
        if item == "- ccpi" or item.startswith(("- ccpi::", "- astra-toolbox")):
            continue
        if item == "- pip":  # conda's pip package: the extra conda packages go before it
            lines.extend(f"  - {package}" for package in extra)
        lines.append(line.replace("./packages/", f"{REPO / 'packages'}/"))
        if item == "- conda-forge" and ccpi_channel:
            lines.append("  - ccpi")
    return "\n".join(lines) + "\n"


def local_packages(spec: str) -> list[str]:
    """Paths (with extras) of this repository's packages in the spec's pip section."""
    items = [line.split("#")[0].strip() for line in spec.splitlines()]
    return [item[2:].strip() for item in items if item.startswith("- ") and f"{REPO / 'packages'}/" in item]


# --- check -------------------------------------------------------------------------------------------------------

CHECK = """
import sys
import numpy as np
import pd_xray.core, pd_xray.io, pd_xray.processing, pd_xray.storage, pd_xray.tomo, pd_xray.server
print("ok|pd_xray libraries and web app load (NumPy " + np.__version__ + ")", flush=True)
import ipykernel
print("ok|Notebook kernel (ipykernel " + ipykernel.__version__ + ")", flush=True)
if sys.argv[1] == "1":
    import astra
    if not astra.use_cuda():
        sys.exit("fail|ASTRA is installed but cannot use the GPU")
    print("ok|ASTRA uses the GPU", flush=True)
    from pd_xray.tomo import reconstruct_slice
    # A centred disc (radius 30 px, attenuation 0.02 per px): FBP must give 0.02 inside it.
    x = np.arange(128) - 63.5
    sinogram = np.tile(2 * 0.02 * np.sqrt(np.clip(30**2 - x**2, 0, None)), (180, 1)).astype(np.float32)
    image = reconstruct_slice(sinogram, np.linspace(0, 180, 180, endpoint=False), "degree")
    centre = float(image[54:74, 54:74].mean())
    if abs(centre - 0.02) > 0.002:
        sys.exit(f"fail|GPU test reconstruction gave {centre:.4f} instead of 0.0200")
    print("ok|GPU test reconstruction (CIL + ASTRA) is correct", flush=True)
"""


def check(conda: str, name: str, reconstruction: bool) -> None:
    with tempfile.TemporaryDirectory() as folder, ui.Spinner("Testing the installation"):
        script = Path(folder) / "check_pd_xray.py"
        script.write_text(CHECK)
        result = subprocess.run(
            [conda, "run", "-n", name, "python", str(script), "1" if reconstruction else "0"],
            capture_output=True, text=True,
        )  # fmt: skip
    for line in (result.stdout + result.stderr).splitlines():
        status, _, text = line.partition("|")
        if status == "ok":
            ui.ok(text)
        elif status == "fail":
            ui.fail(text)
    if result.returncode != 0:
        with LOG.open("a") as log:
            log.write("\n$ check\n" + result.stdout + result.stderr)
        for line in result.stderr.strip().splitlines()[-15:]:
            if not line.startswith("fail|"):
                print("    " + ui.dim(line))
        raise SetupError(f"The environment was made but does not work. Send {LOG} to the pd_xray maintainers.")


# --- main --------------------------------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dev", action="store_true", help="developer setup (environment-dev.yml), no question")
    parser.add_argument("--name", help="environment name (default: pd-xray, or pd-xray-dev for the developer setup)")
    parser.add_argument("--update", action="store_true", help="update an existing setup (after `git pull`)")
    parser.add_argument("--no-reconstruction", action="store_true", help="skip CIL + ASTRA (GPU reconstruction)")
    parser.add_argument("--rebuild-cil", action="store_true", help="compile CIL from source again")
    parser.add_argument("--yes", "-y", action="store_true", help="no questions: take the defaults")
    parser.add_argument("--verbose", "-v", action="store_true", help="show every line conda and pip print")
    args = parser.parse_args()

    ui.banner("pd_xray setup", "Installs or updates pd_xray on this computer")

    ui.section("Looking for conda")
    conda = ui.find_conda() or install_miniforge(args.yes)
    ui.ok(f"conda: {ui.dim(conda)}")

    ui.section("Checking this computer")
    details = ui.conda_json(conda, "info")
    cuda = driver_cuda(details)
    jetson = Path("/etc/nv_tegra_release").exists()
    ui.ok(f"System: {platform.system()} {platform.machine()}")
    if cuda:
        gpus = ", ".join(gpu_names()) or "found"
        ui.ok(f"NVIDIA GPU: {gpus} {ui.dim('(driver supports CUDA ' + cuda + ')')}")
    else:
        ui.warn("No NVIDIA GPU driver found: GPU reconstruction can't be installed. Everything else can.")
    environments = {env.name: env for env in ui.pd_xray_environments(conda)}
    for env in environments.values():
        ui.ok(f"pd_xray environment found: {ui.bold(env.name)} {ui.dim('(' + env.kind + ')')}")

    ui.section("What do you need?")
    dev = args.dev or (
        not args.yes
        and ui.choose(
            "Which setup?",
            [f"Standard   {ui.dim('web app, libraries, notebooks (most users)')}",
             f"Developer  {ui.dim('+ tests and code checkers; code edits take effect directly')}"],
        ) == 1
    )  # fmt: skip
    name = args.name or ("pd-xray-dev" if dev else "pd-xray")
    prefix = env_prefix(conda, name)
    finished = prefix is not None and ui.read_marker(prefix) is not None
    if finished and not args.update:
        ui.ok(f"pd_xray is already set up in '{name}'.")
        if args.yes or not ui.ask_yes_no("Update it? (only needed after `git pull`)", False):
            print(f"\n  Nothing changed. Open pd_xray with:  {ui.command('python3 run.py')}\n")
            return

    reconstruction = not args.no_reconstruction and cuda is not None and not jetson
    if jetson and cuda:
        ui.warn("This is a Jetson: conda's CUDA builds don't run on it, so GPU reconstruction is skipped.")
    elif reconstruction and not args.yes:
        reconstruction = ui.ask_yes_no("Install GPU reconstruction (tomography, CIL + ASTRA)?", True)
    cil_from_conda = False
    if reconstruction:
        with ui.Spinner("Looking for a ready-made CIL for this computer"):
            cil_from_conda = cil_on_conda(conda)

    base = REPO / ("environment-dev.yml" if dev else "environment.yml")
    extra: list[str] = []
    if reconstruction:
        extra = [ASTRA, f"cuda-version={cuda}"]
        if MATPLOTLIB.split("=")[0] not in base.read_text():
            extra += [MATPLOTLIB, "jupyterlab"]  # the reconstruction notebooks
        extra += [f"ccpi::cil={CIL_VERSION}"] if cil_from_conda else CIL_SOURCE_DEPS + CIL_BUILD_DEPS
    if not reconstruction:
        recon_text = "no"
    elif cil_from_conda:
        recon_text = "yes " + ui.dim(f"(CIL {CIL_VERSION} ready-made, CUDA {cuda})")
    else:
        recon_text = "yes " + ui.dim(f"(CIL {CIL_VERSION} compiled here: no ready-made build; CUDA {cuda})")
    action = "update" if finished else ("finish the setup that stopped" if prefix else "new")
    ui.box("Plan", [
        ("Environment", f"{ui.bold(name)} ({action})"),
        ("Setup", "developer" if dev else "standard"),
        ("GPU reconstruction", recon_text),
        ("Time", "about 5-20 minutes, mostly downloads"),
        ("Log", ui.dim(str(LOG))),
    ])  # fmt: skip
    if not (args.yes or ui.ask_yes_no("Start?", True)):
        print("\n  Nothing changed.\n")
        return

    runner = Runner(args.verbose)
    total = 3 if reconstruction else 2
    ui.section(f"Step 1/{total}: the conda environment '{name}'")
    hint = (
        f"conda found no ASTRA build for CUDA {cuda}? Update the NVIDIA driver, or run again with --no-reconstruction."
        if reconstruction
        else ""
    )
    spec = environment_spec(base, extra, cil_from_conda)
    with tempfile.TemporaryDirectory() as folder:
        spec_file = Path(folder) / "environment.yml"
        spec_file.write_text(spec)
        if prefix:
            cmd = [conda, "env", "update", "-n", name, "-f", str(spec_file), "--prune"]
            runner.run("Updating packages", cmd, hint=hint)
        else:
            cmd = [conda, "env", "create", "-n", name, "-f", str(spec_file)]
            runner.run("Downloading and installing packages", cmd, hint=hint)
    if prefix and not dev:  # pip skips the repo's packages when their version is unchanged: copy them again
        cmd = in_env(conda, name, "python", "-m", "pip", "install", "--no-deps", "--force-reinstall")
        runner.run("Copying the pd_xray packages", cmd + local_packages(spec))

    if reconstruction:
        ui.section(f"Step 2/{total}: CIL (the reconstruction library)")
        if cil_from_conda:
            ui.ok("Installed ready-made with the environment")
        elif installed_cil(conda, name) == CIL_VERSION and not args.rebuild_cil:
            ui.ok(f"CIL {CIL_VERSION} is already compiled")
        else:
            cmd = in_env(conda, name, "python", "-m", "pip", "install", "--no-deps", "--no-build-isolation")
            runner.run(
                f"Compiling CIL {CIL_VERSION}",
                cmd + ["--force-reinstall", CIL_SOURCE],
                env={"SETUPTOOLS_SCM_PRETEND_VERSION": CIL_VERSION},
                hint="Compiling CIL needs internet access to github.com.",
            )

    ui.section(f"Step {total}/{total}: checking that everything works")
    check(conda, name, reconstruction)
    prefix = prefix or env_prefix(conda, name)
    if prefix is not None:
        marker = {
            "repository": str(REPO), "dev": dev, "reconstruction": reconstruction, "cuda": cuda,
            "cil": ("conda" if cil_from_conda else "source") if reconstruction else None,
            "finished": datetime.now().isoformat(timespec="seconds"),
        }  # fmt: skip
        (prefix / ui.MARKER).parent.mkdir(exist_ok=True)
        (prefix / ui.MARKER).write_text(json.dumps(marker, indent=2) + "\n")

    ui.box("pd_xray is ready", [
        ("Environment", ui.bold(name)),
        ("Open it", ui.command("python3 run.py".ljust(29)) + ui.dim("a terminal ready to use pd_xray")),
        ("Update", ui.command("python3 install.py --update".ljust(29)) + ui.dim("after git pull")),
    ], colour="32")  # fmt: skip
    if not args.yes and ui.INTERACTIVE and ui.ask_yes_no("Open pd_xray now?", True):
        os.execv(sys.executable, [sys.executable, str(REPO / "run.py"), "--name", name])
    print()


if __name__ == "__main__":
    try:
        main()
    except SetupError as error:
        print()
        ui.fail("Setup stopped.")
        for line in str(error).splitlines():
            print("    " + line)
        print()
        sys.exit(1)
    except KeyboardInterrupt:
        print()
        ui.warn("Setup cancelled. Run it again to continue: finished steps are reused.")
        sys.exit(130)
