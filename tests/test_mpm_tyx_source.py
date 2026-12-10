"""Check the bundled MPM algorithms against the verified Newton-TYX sources."""

import hashlib
import json
from pathlib import Path


def test_bundled_mpm_matches_migrated_sources():
    root = Path(__file__).resolve().parents[1] / "src" / "mpm_tyx"
    manifest = json.loads((root / "SOURCE.json").read_text(encoding="utf-8"))
    sources = {p.name for p in root.glob("*.py") if not p.name.startswith("_")}
    assert sources == set(manifest["sha256"])
    for name, expected in manifest["sha256"].items():
        text = (root / name).read_text(encoding="utf-8")
        for original, bundled in manifest["import_replacements"].items():
            text = text.replace(bundled, original)
        assert hashlib.sha256(text.encode()).hexdigest() == expected, name
