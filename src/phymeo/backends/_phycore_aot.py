"""Find the optional native PhyCore programs in the installed wheel."""

import json
from functools import cache
from pathlib import Path


@cache
def _programs():
    root = Path(__file__).resolve().parents[1]
    config = root / "_phycore_aot_info.json"
    if not config.is_file():
        return None
    from tyx.aot_package import KernelSet

    info = json.loads(config.read_bytes())
    return KernelSet(root / "_phycore_aot", info["manifest_sha256"])


def prepare(device):
    programs = _programs()
    if programs is None:
        return "jit"
    programs.prepare(device)
    return "aot"


def bind(module, name):
    programs = _programs()
    if programs is None:
        raise RuntimeError("Projected PhyCore kernel requires its installed AOT manifest")
    return programs.bind(module, name)
