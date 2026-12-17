"""Check the bundled MPM algorithms against the verified Newton-TYX sources."""

import hashlib
import json
from pathlib import Path


def test_bundled_mpm_matches_migrated_sources():
    root = Path(__file__).resolve().parents[2] / "src" / "mpm_tyx"
    manifest = json.loads((root / "SOURCE.json").read_text(encoding="utf-8"))
    sources = {p.name for p in root.glob("*.py") if not p.name.startswith("_")}
    assert sources == set(manifest["sha256"])
    for name, expected in manifest["sha256"].items():
        text = (root / name).read_text(encoding="utf-8")
        if name in manifest["host_adaptations"]:
            assert hashlib.sha256(text.encode()).hexdigest() == manifest["host_adaptations"][name], name
            continue
        if name in {"implicit_mpm_solver_kernels.py", "rasterized_collisions.py"}:
            text = text.replace("from ._particles import PARTICLE_ACTIVE", "import newton")
            text = text.replace("PARTICLE_ACTIVE", "newton.ParticleFlags.ACTIVE")
        if name == "render_grains.py":
            text = text.replace("from ._particles import ParticleFrame", "import newton")
            text = text.replace("ParticleFrame", "newton.State")
        for original, bundled in manifest["import_replacements"].items():
            text = text.replace(bundled, original)
        assert hashlib.sha256(text.encode()).hexdigest() == expected, name
