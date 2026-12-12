"""Lazy import of CIL (Core Imaging Library), which is installed with conda only."""

import importlib
from typing import Any

from pd_xray.core import MissingDependencyError

INSTALL = (
    "python3 install.py (in the pd_xray folder; any platform), or on x86: "
    "conda install -c conda-forge -c ccpi cil=26.0.0 astra-toolbox=2.5.0 matplotlib-base"
)


def cil_module(module: str) -> Any:
    """Import a CIL module, or explain how to install CIL (conda only)."""
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise MissingDependencyError(
            f"This needs CIL and ASTRA ({error}). They are not on PyPI; install them with: {INSTALL}"
        ) from error
