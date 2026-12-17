"""Optional backends must execute when explicitly required, never silently skip."""

import importlib.util
import os
from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--tyx-mode", default="interpret", choices=["interpret", "cpu_cpp", "cpu_llvm", "cuda"]
    )
    parser.addoption(
        "--require-tyx",
        action="store_true",
        help="Fail instead of skipping if the optional tyx package is absent.",
    )
    parser.addoption(
        "--require-phycore-cuda",
        action="store_true",
        help="Require the native CUDA payload, TYX and CUDA hardware for the integration run.",
    )


def pytest_configure(config):
    integration = config.getoption("--require-phycore-cuda")
    if integration:
        manifest = os.environ.get("PHYMEO_PHYCORE_SOURCES")
        if not manifest or not Path(manifest).is_file():
            raise pytest.UsageError(
                "--require-phycore-cuda requires PHYMEO_PHYCORE_SOURCES to name a payload manifest"
            )
    if integration or config.getoption("--require-tyx"):
        if importlib.util.find_spec("tyx") is None:
            raise pytest.UsageError("the requested TYX backend is not installed")
        tx = importlib.import_module("tyx")
        if integration and not tx.cuda.is_available():
            raise pytest.UsageError("--require-phycore-cuda requires a CUDA device")


@pytest.fixture
def tyx_mode(request):
    if importlib.util.find_spec("tyx") is None:
        pytest.skip("optional tyx package is not installed")
    # CUDA resource lifetime tests need actual device buffers even in an interpret run.
    return getattr(request, "param", request.config.getoption("--tyx-mode"))
