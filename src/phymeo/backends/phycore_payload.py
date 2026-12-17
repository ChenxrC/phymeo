"""Explicit frozen PhyCore native payload; no Newton or Warp loader."""

import json
import platform
import struct
import sys
import sysconfig
from dataclasses import dataclass
from hashlib import file_digest
from importlib import metadata, util
from pathlib import Path
from threading import Lock

CUBINS = (
    "mw_phycoreCudaBackEnd.cubin", "hostAssitRuntimeCudaBackEnd.cubin",
    *(f"solverMathDx_b{size}.cubin" for size in (32, 64, 96, 128)),
)
_LOCK = Lock()
_LOADED = None
TYX_VERSION = "0.2.0a2"
_FRONTEND_TYX_PAIR = ("0.0.0a25.dev1", TYX_VERSION)


def _validate_host_python():
    # The Host uses cp313. A free-threaded cp313t build can enable the GIL
    # at runtime without changing its extension ABI.
    version = sys.version_info
    bits = struct.calcsize("P") * 8
    gil = getattr(sys, "_is_gil_enabled", lambda: False)()
    threaded = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    debug = hasattr(sys, "gettotalrefcount")
    if (sys.implementation.name != "cpython" or version[:2] != (3, 13)
            or bits != 64 or not gil or threaded or debug):
        raise RuntimeError(
            "PhyCore requires standard 64-bit CPython 3.13.x (cp313) with GIL enabled. "
            f"Host reports {sys.implementation.name} {'.'.join(map(str, version[:3]))}, "
            f"{bits}-bit, GIL={gil}, free_threaded={threaded}, debug={debug}"
        )


@dataclass(frozen=True)
class PhyCorePayload:
    """Paths and independently recorded hashes; caller owns provenance/notice records.

    The six CUBINs must be siblings. This experimental input is not a replacement
    for the future installed SDK payload manifest or its distribution checks.
    """

    native_path: str
    cubin_directory: str
    native_sha256: str
    cubin_sha256: tuple[tuple[str, str], ...]
    cubin_sm: int = 120
    uses_phymeo_host: bool = False
    explicit_bindings: bool = False

    @classmethod
    def from_sources(cls, path, *, device="cuda:0"):
        """Load pinned native sources or the installed SDK's per-SM manifest."""
        path = Path(path).resolve(strict=True)
        sources = json.loads(path.read_text(encoding="utf-8-sig"))
        schema = sources.get("schema_version", 1)
        if type(schema) is not int or schema not in (1, 2, 3, 4):
            raise ValueError("unsupported PhyCore payload manifest version")
        if schema == 4 and (sources.get("kernel_contract") != "phycore-1.0.3"
                            or type(sources.get("host_bindings_abi")) is not int
                            or sources["host_bindings_abi"] != 1):
            raise ValueError("unsupported PhyCore kernel or Host bindings contract")
        if schema == 3:
            if sources.get("kernel_contract") != "phycore-1.0.3" or "native_host" in sources:
                raise ValueError("expected a kernel-only phycore-1.0.3 manifest")
            if metadata.version("phymeo-phycore-host") != "0.1.0a5.dev7":
                raise RuntimeError("install the matching PHYMEO CUDA Host wheel")
            spec = util.find_spec("_phymeo_phycore_host")
            if spec is None or spec.origin is None:
                raise RuntimeError("installed PHYMEO CUDA Host extension is missing")
            dist = metadata.distribution("phymeo-phycore-host")
            native = Path(spec.origin).resolve(strict=True)
            installed = next((f for f in dist.files or () if dist.locate_file(f).resolve() == native), None)
            if installed is None or installed.hash is None or installed.hash.mode != "sha256":
                raise RuntimeError("cannot verify PHYMEO CUDA Host against its wheel RECORD")
            from base64 import urlsafe_b64decode
            host_hash = urlsafe_b64decode(installed.hash.value + "==").hex()
        else:
            host = sources["native_host"]
            native, host_hash = path.parent / host["path"], host["sha256"]
        if schema >= 2:
            import tyx as tx

            selected = tx.get_device(device)
            if not selected.is_cuda:
                raise ValueError("a native payload needs a CUDA device")
            groups = sources["cubins_by_sm"]
            target = str(selected.arch)
            if target == "89" and target not in groups:
                target = "86"
            if target not in groups:
                raise ValueError(f"payload has no CUBIN group for sm_{selected.arch}")
            cubins, sm = groups[target], int(target)
        else:
            cubins = sources["cubins"]
            sm = cubins.get("sm", 120)
        return cls(str(native), str(path.parent / cubins["directory"]),
                   host_hash, tuple((f["name"], f["sha256"]) for f in cubins["files"]),
                   cubin_sm=sm, uses_phymeo_host=schema == 3, explicit_bindings=schema == 4)

    def require_device(self, device):
        if type(self.cubin_sm) is not int or self.cubin_sm < 10:
            raise ValueError("invalid PhyCore CUBIN architecture")
        if not device.is_cuda or not (
            device.arch // 10 == self.cubin_sm // 10 and device.arch >= self.cubin_sm
        ):
            raise RuntimeError(f"PhyCore CUBIN target sm_{self.cubin_sm} is incompatible with {device}")

    def validate(self):
        if sys.platform not in ("win32", "linux") or platform.machine().lower() not in ("amd64", "x86_64"):
            raise RuntimeError("PhyCore requires x86-64 Windows or Linux")
        _validate_host_python()
        tyx_version = metadata.version("tyx-compute")
        if self.uses_phymeo_host or self.explicit_bindings:
            if tyx_version != TYX_VERSION:
                raise RuntimeError("PHYMEO CUDA Host requires TYX " + TYX_VERSION)
        elif (pair := (metadata.version("phycore-tyx-frontend"), tyx_version)) != _FRONTEND_TYX_PAIR:
            raise RuntimeError(
                f"PhyCore requires frontend/TYX {_FRONTEND_TYX_PAIR!r}, got {pair!r}"
            )
        hashes = dict(self.cubin_sha256)
        if len(self.cubin_sha256) != 6 or set(hashes) != set(CUBINS):
            raise ValueError("exactly six frozen CUBIN hashes are required")
        native = Path(self.native_path).resolve(strict=True)
        directory = Path(self.cubin_directory).resolve(strict=True)
        files = [(native, self.native_sha256)] + [(directory / n, hashes[n]) for n in CUBINS]
        for path, expected in files:
            with path.open("rb") as source:
                actual = file_digest(source, "sha256").hexdigest()
            if actual != expected.lower():
                raise RuntimeError(f"PhyCore frozen payload mismatch: {path.name}")
        return native, directory

    def load(self):
        global _LOADED
        native, directory = self.validate()
        identity = (str(native), str(directory), self.native_sha256.lower(), self.cubin_sm,
                    self.explicit_bindings, self.uses_phymeo_host,
                    tuple(sorted((n, h.lower()) for n, h in self.cubin_sha256)))
        with _LOCK:
            if _LOADED is not None:
                if _LOADED[0] != identity:
                    raise RuntimeError("a different PhyCore payload is already loaded")
                return _LOADED[1]
            name = ("phymeo.backends._phymeo_phycore_host" if self.uses_phymeo_host
                    else "phymeo.backends.mw_phycore_native_host")
            if name in sys.modules:
                raise RuntimeError("PhyCore native module name is occupied")
            spec = util.spec_from_file_location(name, native)
            module = util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if module.P2PE_RUNTIME_ABI != 1 or module.P2PE_CUDA_ARRAY_INTERFACE_ABI != 1:
                raise RuntimeError("PhyCore native ABI mismatch")
            if self.explicit_bindings and getattr(module, "PHYCORE_HOST_BINDINGS_ABI", None) != 1:
                raise RuntimeError("payload Host does not support explicit bindings v1")
            module._configure(str(directory / CUBINS[0]))
            sys.modules[name] = module
            _LOADED = identity, module
            return module
