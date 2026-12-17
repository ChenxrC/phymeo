"""Private Windows x64 MWS binding. Importing this module never loads an engine."""

import ctypes as ct
import math
import os
import shutil
from contextlib import ExitStack
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from weakref import finalize
from zipfile import ZipFile

_U32 = ct.c_uint
_PTR = ct.c_void_p


def bridge_path(precision):
    suffix = "64" if precision == "float64" else ""
    key = f"PHYMEO_MRDF{suffix}_LIBRARY"
    override = os.environ.get(key)
    if override:
        path = Path(override)
    else:
        root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
        path = root / "PhyMeo/mrdf/v1" / f"phymeo_mrdf{suffix}.dll"
    if os.name != "nt" or ct.sizeof(_PTR) != 8:
        raise OSError("The built-in MRDF backend requires Windows x64 or a custom adapter")
    if not path.is_absolute() or not path.is_file():
        raise FileNotFoundError(
            f"MRDF bridge not found at {path}. Build native/mrdf with the Phyzoic SDK "
            f"or set {key} to the absolute path of the {precision} bridge"
        )
    return path


@lru_cache(maxsize=2)
def _load_bridge(path, real):
    # Reuse the two host libraries across restarts. Model DLLs are session-owned.
    lib = ct.CDLL(str(path))
    lib.mrdf_abi.argtypes = []
    lib.mrdf_abi.restype = _U32
    if lib.mrdf_abi() != 100 + ct.sizeof(real):
        raise RuntimeError("Incompatible PhyMeo MRDF bridge version")
    lib.mrdf_open.argtypes = [
        ct.c_char_p,
        ct.c_char_p,
        real,
        real,
        ct.POINTER(_U32),
        _U32,
        ct.POINTER(_U32),
        _U32,
        ct.POINTER(ct.c_char),
        _U32,
    ]
    lib.mrdf_open.restype = _PTR
    lib.mrdf_step.argtypes = [_PTR, ct.POINTER(real), _U32, ct.POINTER(real), _U32]
    lib.mrdf_step.restype = ct.c_char_p
    lib.mrdf_close.argtypes = [_PTR]
    lib.mrdf_close.restype = ct.c_int
    return lib


def _reserved(part):
    if hasattr(os.path, "isreserved"):
        return os.path.isreserved(part)
    return PureWindowsPath(part).is_reserved()


def _extract(data, root):
    """Use a private directory per session. Preserve relative paths for nested models."""
    binaries = []
    with ZipFile(BytesIO(data)) as archive:
        for item in archive.infolist():
            parts = PureWindowsPath(item.filename).parts
            if not parts or any(
                part in ("..", ".")
                or part.rstrip(" .") != part
                or ":" in part
                or "/" in part
                or "\\" in part
                or _reserved(part)
                for part in parts
            ):
                raise ValueError(f"invalid MRDF archive path: {item.filename!r}")
            if item.is_dir():
                continue
            target = root.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            if (
                len(parts) == 3
                and parts[:2] == ("binaries", "win64")
                and target.suffix.lower() == ".dll"
            ):
                binaries.append(target)
    if len(binaries) != 1:
        raise ValueError("expected one model DLL under binaries/win64 in MRDF")
    return binaries[0]


def _release(lib, handle):
    if not lib.mrdf_close(handle):
        raise RuntimeError("failed to free MWS instance or CUDA context")


class MRDFRuntime:
    """One native master. Callers supply ordered Real references and own the clock."""

    def __init__(self, resource, digest, inputs, outputs, *, dt, method, tolerance, precision):
        real = {"float32": ct.c_float, "float64": ct.c_double}[precision]
        self._lib = _load_bridge(bridge_path(precision), real)
        data = Path(resource).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"{resource}: MRDF changed after binding")
        self._u = (real * len(inputs))()
        self._y = (real * len(outputs))()
        with ExitStack() as stack:
            root = Path(stack.enter_context(TemporaryDirectory(prefix="pm-")))
            dll = _extract(data, root)
            error = ct.create_string_buffer(2048)
            self._handle = self._lib.mrdf_open(
                str(dll).encode("utf-8"),
                method.encode("ascii"),
                dt,
                tolerance,
                (_U32 * len(inputs))(*inputs),
                len(inputs),
                (_U32 * len(outputs))(*outputs),
                len(outputs),
                error,
                len(error),
            )
            if not self._handle:
                raise RuntimeError(f"{resource}: {error.value.decode('utf-8', 'replace')}")
            stack.callback(_release, self._lib, self._handle)
            self._cleanup = finalize(self, stack.pop_all().close)

    def step(self, values):
        if not self._cleanup.alive:
            raise RuntimeError("MRDF session is closed")
        if len(values) != len(self._u):
            raise ValueError("MRDF input count mismatch")
        self._u[:] = values
        if not all(map(math.isfinite, self._u)):
            raise ValueError("MRDF input outside the model's finite range")
        error = self._lib.mrdf_step(self._handle, self._u, len(self._u), self._y, len(self._y))
        if error:
            raise RuntimeError(error.decode("utf-8", "replace"))
        return tuple(self._y)

    def close(self):
        self._cleanup()
