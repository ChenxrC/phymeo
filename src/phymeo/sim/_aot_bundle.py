"""Owned, bounded AOT manifest admission. This module never imports TYX or CUDA."""

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

SCHEMA = "phymeo-fixed-tree-aot-v2"
PROFILE = "ordinary-fixed-tree-single-world"
ALGORITHM = "legacy-fixed-tree-six-kernel-v1"
TYX_COMMIT = "99f6df7c0fd8fdeef77f97df83914da27b64b7ee"
MAX_FILE = 64 * 1024 * 1024
MAX_TOTAL = 256 * 1024 * 1024


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def require(condition, reason):
    if not condition:
        raise ValueError("AOT: " + reason)


def integer(value, low, high, label):
    require(type(value) is int and low <= value <= high, "invalid " + label)
    return value


def sha(value):
    require(
        type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None, "invalid SHA256"
    )
    return value


def _read(path, limit):
    require(path.is_file(), "missing artifact " + str(path.name))
    require(0 < path.stat().st_size <= limit, "artifact exceeds size bound")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    require(0 < len(data) <= limit, "artifact changed size or exceeds bound")
    return data


def _object_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def _blob(root, record):
    name = record["path"]
    require(
        type(name) is str
        and re.fullmatch(r"[A-Za-z0-9_.-]+", name) is not None
        and name not in (".", ".."),
        "artifact path must be a local basename",
    )
    path = root / name
    require(path.resolve().parent == root, "artifact escapes bundle")
    length = integer(record["nbytes"], 1, MAX_FILE, "artifact length")
    data = _read(path, MAX_FILE)
    require(len(data) == length, "artifact length mismatch")
    require(digest(data) == sha(record["sha256"]), "artifact SHA256 mismatch")
    return data


def _validate(m):
    fields = {
        "schema",
        "profile",
        "target",
        "precision",
        "algorithm",
        "joint_limits",
        "physics_fingerprint",
        "build_key",
        "world",
        "n",
        "producer",
        "buffers",
        "kernels",
        "steps",
        "bindings",
    }
    require(type(m) is dict, "manifest must be an object")
    if m.get("schema") == SCHEMA:
        fields.add("authoring")
    require(set(m) == fields, "manifest fields differ from ABI")
    require(
        m["schema"] in (SCHEMA, "phymeo-fixed-tree-aot-v1")
        and m["profile"] == PROFILE
        and m["algorithm"] == ALGORITHM,
        "unsupported schema/profile/algorithm",
    )
    require(
        type(m["target"]) is str and re.fullmatch(r"sm_[1-9][0-9]{1,2}", m["target"]),
        "unsupported target",
    )
    require(
        m["precision"] == "float32" and m["joint_limits"] == "metadata_only",
        "unsupported precision/joint law",
    )
    sha(m["physics_fingerprint"])
    sha(m["build_key"])
    integer(m["world"], 0, 2**31 - 1, "world")
    n = integer(m["n"], 1, 32, "joint count")
    if "authoring" in m:
        _validate_authoring(m["authoring"], n)
    require(
        m["producer"] == {"tyx_version": "0.1.0a0", "tyx_commit": TYX_COMMIT},
        "unsupported producer ABI",
    )
    require(
        type(m["buffers"]) is list and 7 <= len(m["buffers"]) <= 64, "buffer count out of range"
    )
    records = {}
    for b in m["buffers"]:
        require(
            type(b) is dict and set(b) == {"name", "dtype", "shape", "path", "nbytes", "sha256"},
            "buffer fields differ from ABI",
        )
        name = b["name"]
        require(
            type(name) is str
            and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name)
            and name not in records,
            "invalid/duplicate buffer name",
        )
        require(b["dtype"] in ("<i4", "<f4"), "unsupported buffer dtype")
        require(type(b["shape"]) is list and 1 <= len(b["shape"]) <= 4, "invalid buffer shape")
        size = 4
        for extent in b["shape"]:
            size *= integer(extent, 1, 65536, "buffer extent")
            require(size <= MAX_FILE, "buffer allocation exceeds bound")
        require(size == b["nbytes"], "buffer shape/length mismatch")
        records[name] = b
    expected = {
        "states": ["state0", "state1"],
        "ticks": ["tick0", "tick1"],
        "commands": "commands",
        "status": "status",
        "info": "info",
    }
    require(m["bindings"] == expected, "physical binding differs from ABI")
    for name, dtype, shape in (
        ("state0", "<f4", [1, n, 7]),
        ("state1", "<f4", [1, n, 7]),
        ("tick0", "<i4", [1]),
        ("tick1", "<i4", [1]),
        ("commands", "<f4", [1, n, 10]),
        ("status", "<i4", [1]),
        ("info", "<i4", [1, 4]),
    ):
        require(
            name in records and records[name]["dtype"] == dtype and records[name]["shape"] == shape,
            "physical buffer layout mismatch: " + name,
        )
    kernels = m["kernels"]
    require(type(kernels) is list and 1 <= len(kernels) <= 12, "invalid kernel count")
    for k in kernels:
        require(
            type(k) is dict
            and set(k)
            == {
                "name",
                "path",
                "sha256",
                "nbytes",
                "symbol",
                "block",
                "grid",
                "shared",
                "arguments",
            },
            "kernel fields differ from ABI",
        )
        for field in ("symbol", "name"):
            require(
                type(k[field]) is str and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k[field]),
                "invalid kernel symbol/name",
            )
        integer(k["block"], 1, 1024, "block size")
        integer(k["grid"], 1, 65535, "grid size")
        integer(k["shared"], 0, 49152, "shared bytes")
        require(
            type(k["arguments"]) is list and 1 <= len(k["arguments"]) <= 128,
            "invalid kernel argument count",
        )
        for a in k["arguments"]:
            require(type(a) is dict, "invalid argument")
            typ = a.get("type")
            if typ == "pointer":
                require(
                    set(a) == {"type", "buffer"} and a["buffer"] in records,
                    "unknown pointer buffer",
                )
            elif "dynamic" in a:
                require(a == {"type": "f32", "dynamic": "dt"}, "unsupported dynamic argument")
            else:
                require(
                    set(a) == {"type", "value"} and typ in ("i32", "f32"), "unsupported scalar ABI"
                )
                if typ == "i32":
                    integer(a["value"], -(2**31), 2**31 - 1, "i32 scalar")
                else:
                    require(
                        type(a["value"]) in (int, float)
                        and math.isfinite(a["value"])
                        and abs(a["value"]) <= 3.4028234663852886e38,
                        "invalid FP32 scalar",
                    )
    require(type(m["steps"]) is list and len(m["steps"]) == 2, "two banks required")
    for step in m["steps"]:
        require(type(step) is list and len(step) == 6, "exactly six physical kernels required")
        for index in step:
            integer(index, 0, len(kernels) - 1, "kernel index")


@dataclass(frozen=True, slots=True)
class ModelBundle:
    """Verified owned bytes; hashes provide integrity, not publisher authentication.

    Pass an independently trusted expected_sha256 to authenticate the complete
    manifest and its transitive files. No cache, compiler, driver or JIT is used.
    """

    sha256: str
    _manifest_bytes: bytes
    _buffers: object
    _cubins: tuple
    _author_source: bytes | None = None

    @classmethod
    def load(cls, directory, *, expected_sha256=None):
        root = Path(directory).resolve()
        raw = _read(root / "manifest.json", 1024 * 1024)
        expected = _read(root / "manifest.sha256", 128).decode("ascii").strip()
        require(digest(raw) == sha(expected), "manifest SHA256 mismatch")
        if expected_sha256 is not None:
            require(digest(raw) == sha(expected_sha256.lower()), "trusted manifest SHA256 mismatch")
        try:
            m = json.loads(
                raw,
                object_pairs_hook=_object_pairs,
                parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite JSON")),
            )
            _validate(m)
        except (KeyError, TypeError, OverflowError) as error:
            raise ValueError("AOT: malformed manifest") from error
        total = sum(b["nbytes"] for b in m["buffers"] + m["kernels"])
        if "authoring" in m:
            total += m["authoring"]["file"]["nbytes"]
        require(total <= MAX_TOTAL, "bundle exceeds total allocation bound")
        buffers = {b["name"]: _blob(root, b) for b in m["buffers"]}
        cubins = tuple(_blob(root, k) for k in m["kernels"])
        require(
            all(c.startswith(b"\x7fELF") for c in cubins),
            "only native CUBIN ELF is accepted; no PTX/JIT",
        )
        source = _blob(root, m["authoring"]["file"]) if "authoring" in m else None
        return cls(digest(raw), raw, MappingProxyType(buffers), cubins, source)

    def build_model(self):
        """Rebuild the frozen declaration from owned source data, without its old directory."""
        from ._aot_model import build_model

        return build_model(self)

    @property
    def manifest(self):
        return json.loads(self._manifest_bytes)

    @property
    def target(self):
        return self.manifest["target"]

    def buffer_bytes(self, name):
        return self._buffers[name]


def _validate_authoring(a, n):
    fields = {
        "schema",
        "source",
        "file",
        "record_identity",
        "options",
        "drive_q_indices",
        "drive_v_indices",
        "instance_name",
        "gravity",
        "base_position",
        "base_orientation",
        "q",
        "qd",
        "kp",
        "kd",
        "effort_limit",
    }
    require(
        type(a) is dict and set(a) == fields and a["schema"] == "phymeo-aot-authoring-urdf-v1",
        "invalid portable authoring schema",
    )
    for key in ("source", "instance_name"):
        require(
            type(a[key]) is str and 0 < len(a[key]) <= 32768 and a[key] == a[key].strip(),
            "invalid authoring " + key,
        )
    sha(a["record_identity"])
    require(
        type(a["options"]) is dict and len(canonical(a["options"])) <= 65536,
        "invalid importer options",
    )
    require(
        type(a["file"]) is dict
        and set(a["file"]) == {"path", "sha256", "nbytes"}
        and a["file"]["path"] == "source.urdf",
        "invalid portable source file",
    )
    integer(a["file"]["nbytes"], 1, 16 * 1024 * 1024, "source length")
    sha(a["file"]["sha256"])
    for key in ("drive_q_indices", "drive_v_indices"):
        values = a[key]
        require(type(values) is list and len(values) <= n, "invalid drive map")
        for value in values:
            integer(value, 0, n - 1, "drive index")
        require(len(set(values)) == len(values), "duplicate drive index")
    require(a["drive_q_indices"] == a["drive_v_indices"], "fixed tree needs scalar Q/V drive map")
    d = len(a["drive_v_indices"])
    for key, size in (
        ("gravity", 3),
        ("base_position", 3),
        ("base_orientation", 4),
        ("q", n),
        ("qd", n),
        ("kp", d),
        ("kd", d),
        ("effort_limit", d),
    ):
        values = a[key]
        require(
            type(values) is list
            and len(values) == size
            and all(type(v) in (int, float) and math.isfinite(v) for v in values),
            "invalid authoring numeric field " + key,
        )
