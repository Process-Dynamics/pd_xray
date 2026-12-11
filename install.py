#!/usr/bin/env python3
"""Set up (or update) pd_xray on this computer with one command.

    python3 install.py              # web app + libraries; + reconstruction if there is an NVIDIA GPU
    python3 install.py --dev        # developer environment (tests, linters, Node), editable packages
    python3 install.py --help

Run it again after `git pull` to update. Steps:
1. Find conda, or offer to install Miniforge.
2. Detect the platform (x86_64 / aarch64) and the NVIDIA driver's CUDA version.
3. Create or update the conda environment from environment.yml (or environment-dev.yml), adding CIL + ASTRA for
   reconstruction pinned to this driver's CUDA version.
4. Where conda has no CIL build (e.g. aarch64 / DGX Spark), build CIL from its source release.
5. Check the installation, including a small GPU reconstruction.

Standard library only: it runs on the system Python before any environment exists.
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
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent
CIL_VERSION = "26.0.0"
CIL_SOURCE = f"https://github.com/TomographicImaging/CIL/archive/refs/tags/v{CIL_VERSION}.tar.gz"
ASTRA = "astra-toolbox=2.5.0"
MATPLOTLIB = "matplotlib-base=3.11.2"  # imported by cil.processors
# CIL's runtime dependencies + its build tools, for building CIL from source (no Intel IPP: x86 only, optional).
CIL_SOURCE_DEPS = ["numba", "pywavelets", "tqdm", "packaging"]
CIL_BUILD_DEPS = ["cxx-compiler", "cmake", "ninja", "scikit-build-core", "setuptools-scm"]
MINIFORGE = "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-{system}-{machine}.sh"


class SetupError(Exception):
    """A step failed; the message says what to do."""


def step(text: str) -> None:
    print(f"\n==> {text}", flush=True)


def info(text: str) -> None:
    print(f"    {text}", flush=True)


def run(cmd: list[str], env: dict[str, str] | None = None, hint: str = "") -> None:
    """Run a command with its output shown live; raise SetupError if it fails."""
    print("    $ " + " ".join(cmd), flush=True)
    result = subprocess.run(cmd, env={**os.environ, **(env or {})})
    if result.returncode != 0:
        raise SetupError(f"This command failed (exit code {result.returncode}):\n  {' '.join(cmd)}\n{hint}".rstrip())


def output(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def ask(question: str, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    if not sys.stdin.isatty():
        raise SetupError(f"{question} Run again with --yes to accept.")
    return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")


# --- 1. conda ---------------------------------------------------------------------------------------------------


def find_conda() -> str | None:
    candidates = [os.environ.get("CONDA_EXE", ""), shutil.which("conda") or ""]
    home = Path.home()
    for root in ("miniforge3", "mambaforge", "miniconda3", "anaconda3"):
        candidates.append(str(home / root / "bin" / "conda"))
    candidates.append("/opt/conda/bin/conda")
    return next((c for c in candidates if c and Path(c).is_file()), None)


def install_miniforge(assume_yes: bool) -> str:
    system = platform.system()
    if system not in ("Linux", "Darwin"):
        raise SetupError(
            "conda was not found. Install Miniforge from https://conda-forge.org/download/, then run this again "
            "from the 'Miniforge Prompt'."
        )
    prefix = Path.home() / "miniforge3"
    if not ask(f"conda was not found. Install Miniforge (free, conda-forge) into {prefix}?", assume_yes):
        raise SetupError("conda is needed. Install Miniforge from https://conda-forge.org/download/ and run again.")
    machine = platform.machine()
    url = MINIFORGE.format(system="MacOSX" if system == "Darwin" else "Linux", machine=machine)
    with tempfile.TemporaryDirectory() as folder:
        installer = Path(folder) / "miniforge.sh"
        info(f"Downloading {url}")
        urllib.request.urlretrieve(url, installer)
        run(["bash", str(installer), "-b", "-p", str(prefix)])
    conda = str(prefix / "bin" / "conda")
    question = "Make `conda activate` work in new terminals (runs `conda init`, edits your shell start-up file)?"
    if ask(question, assume_yes):
        run([conda, "init"])
    return conda


# --- 2. platform and GPU ----------------------------------------------------------------------------------------


def conda_info(conda: str) -> dict:
    result = output([conda, "info", "--json"])
    if result.returncode != 0:
        raise SetupError(f"`conda info` failed:\n{result.stderr}")
    return json.loads(result.stdout)


def driver_cuda(details: dict) -> str | None:
    """CUDA version the NVIDIA driver supports ("13.0"), from conda's __cuda virtual package; None without one."""
    for name, version, *_ in details.get("virtual_pkgs", []):
        if name == "__cuda":
            return ".".join(version.split(".")[:2])
    return None


def cil_on_conda(conda: str) -> bool:
    """Whether the ccpi channel has a CIL build for this platform."""
    result = output(
        [conda, "search", "--json", "--override-channels", "-c", "ccpi", "-c", "conda-forge", f"cil={CIL_VERSION}"]
    )
    try:
        return bool(json.loads(result.stdout).get("cil"))
    except (json.JSONDecodeError, AttributeError):
        return False


# --- 3. environment ---------------------------------------------------------------------------------------------


def environment_spec(base: Path, extra: list[str], ccpi_channel: bool) -> str:
    """The environment file with reconstruction packages added and package paths made absolute.

    The base file's own CIL/ASTRA lines (x86 dev file) are dropped: this script decides them for this computer.
    """
    lines: list[str] = []
    for line in base.read_text().splitlines():
        item = line.split("#")[0].strip()
        if item in ("- ccpi",) or item.startswith(("- ccpi::", "- astra-toolbox")):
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


def env_exists(conda: str, name: str) -> bool:
    envs = json.loads(output([conda, "env", "list", "--json"]).stdout).get("envs", [])
    return any(Path(env).name == name and Path(env).parent.name == "envs" for env in envs)


def in_env(conda: str, name: str, *args: str) -> list[str]:
    return [conda, "run", "--no-capture-output", "-n", name, *args]


def installed_cil(conda: str, name: str) -> str | None:
    result = output([conda, "run", "-n", name, "python", "-c", "import cil; print(cil.__version__)"])
    return result.stdout.strip() if result.returncode == 0 else None


# --- 5. check ---------------------------------------------------------------------------------------------------

CHECK = """
import sys
import numpy as np
import pd_xray.core, pd_xray.io, pd_xray.processing, pd_xray.storage, pd_xray.tomo, pd_xray.server
print("    pd_xray packages import: ok (NumPy " + np.__version__ + ")")
if sys.argv[1] == "1":
    import astra
    if not astra.use_cuda():
        sys.exit("ASTRA is installed but cannot use the GPU.")
    from pd_xray.tomo import reconstruct_slice
    # A centred disc (radius 30 px, attenuation 0.02 per px): FBP must give 0.02 inside it.
    x = np.arange(128) - 63.5
    sinogram = np.tile(2 * 0.02 * np.sqrt(np.clip(30**2 - x**2, 0, None)), (180, 1)).astype(np.float32)
    image = reconstruct_slice(sinogram, np.linspace(0, 180, 180, endpoint=False), "degree")
    centre = float(image[54:74, 54:74].mean())
    if abs(centre - 0.02) > 0.002:
        sys.exit(f"GPU reconstruction gave {centre:.4f} instead of 0.0200.")
    print("    GPU reconstruction (CIL + ASTRA): ok")
"""


# --- main -------------------------------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dev", action="store_true", help="developer environment (environment-dev.yml)")
    parser.add_argument("--name", help="environment name (default: pd-xray, or pd-xray-dev with --dev)")
    parser.add_argument("--no-reconstruction", action="store_true", help="skip CIL + ASTRA (GPU reconstruction)")
    parser.add_argument("--rebuild-cil", action="store_true", help="build CIL from source again")
    parser.add_argument("--yes", "-y", action="store_true", help="answer yes to every question")
    args = parser.parse_args()
    name = args.name or ("pd-xray-dev" if args.dev else "pd-xray")
    base = REPO / ("environment-dev.yml" if args.dev else "environment.yml")

    step("1/5 Finding conda")
    conda = find_conda() or install_miniforge(args.yes)
    info(conda)

    step("2/5 Checking this computer")
    details = conda_info(conda)
    cuda = driver_cuda(details)
    info(f"platform: {details.get('platform')}, NVIDIA driver CUDA: {cuda or 'none found'}")
    reconstruction = not args.no_reconstruction
    cil_from_conda = False
    if reconstruction and cuda is None:
        reconstruction = False
        info("No NVIDIA GPU driver found: GPU reconstruction (CIL + ASTRA) is skipped. Everything else is installed.")
    elif reconstruction and Path("/etc/nv_tegra_release").exists():
        reconstruction = False
        info("Jetson found: conda's CUDA builds don't run on it, so GPU reconstruction is skipped.")
    if reconstruction:
        info("Looking for a CIL build on conda...")
        cil_from_conda = cil_on_conda(conda)
        info(f"CIL {CIL_VERSION}: {'conda package' if cil_from_conda else 'no conda build here, built from source'}")

    extra: list[str] = []
    if reconstruction:
        extra = [ASTRA, f"cuda-version={cuda}"]
        if MATPLOTLIB.split("=")[0] not in base.read_text():
            extra += [MATPLOTLIB, "jupyterlab"]  # the reconstruction notebooks
        extra += [f"ccpi::cil={CIL_VERSION}"] if cil_from_conda else CIL_SOURCE_DEPS + CIL_BUILD_DEPS

    exists = env_exists(conda, name)
    step(f"3/5 {'Updating' if exists else 'Creating'} the conda environment '{name}' (can take several minutes)")
    spec = environment_spec(base, extra, cil_from_conda)
    hint = (
        f"If conda found no ASTRA build for CUDA {cuda}, update the NVIDIA driver, or run again with "
        "--no-reconstruction."
        if reconstruction
        else ""
    )
    with tempfile.TemporaryDirectory() as folder:
        spec_file = Path(folder) / "environment.yml"
        spec_file.write_text(spec)
        if exists:
            run([conda, "env", "update", "-n", name, "-f", str(spec_file), "--prune"], hint=hint)
        else:
            run([conda, "env", "create", "-n", name, "-f", str(spec_file)], hint=hint)
    if exists and not args.dev:  # pip skips the repo's packages when their version is unchanged: copy them again
        run(
            in_env(
                conda, name, "python", "-m", "pip", "install", "--no-deps", "--force-reinstall", *local_packages(spec)
            )
        )

    step("4/5 CIL (reconstruction library)")
    if not reconstruction:
        info("skipped")
    elif cil_from_conda:
        info("installed from conda")
    elif installed_cil(conda, name) == CIL_VERSION and not args.rebuild_cil:
        info(f"CIL {CIL_VERSION} already built")
    else:
        info(f"Building CIL {CIL_VERSION} from source (a few minutes)")
        run(
            in_env(
                conda,
                name,
                "python",
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-build-isolation",
                "--force-reinstall",
                CIL_SOURCE,
            ),
            env={"SETUPTOOLS_SCM_PRETEND_VERSION": CIL_VERSION},
            hint="Building CIL needs internet access to github.com.",
        )

    step("5/5 Checking the installation")
    with tempfile.TemporaryDirectory() as folder:
        check = Path(folder) / "check_pd_xray.py"
        check.write_text(CHECK)
        run(
            in_env(conda, name, "python", str(check), "1" if reconstruction else "0"),
            hint="The environment was created but does not work. Send this output to the pd_xray maintainers.",
        )

    print(f"\nDone. To use pd_xray:\n\n  conda activate {name}\n  pd-xray serve --root /path/to/your/data\n")
    if exists:
        return
    if conda != shutil.which("conda"):
        print(f"(If `conda activate` is unknown, open a new terminal or run: {conda} init)\n")


if __name__ == "__main__":
    try:
        main()
    except SetupError as error:
        print(f"\nSetup stopped: {error}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nSetup cancelled. Run it again to continue; finished steps are reused.", file=sys.stderr)
        sys.exit(130)
