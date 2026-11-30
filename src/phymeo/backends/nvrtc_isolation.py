"""Opt-in, supervised NVRTC compilation; never changes generated CUDA or physics.

The caller supplies a first-chance Windows debugger supervisor. Compiler failures
leave immutable attempt directories; neither stale locks nor failed keys retry.
This adapter replaces only TYX's cubin builder within an explicit context.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

SCHEMA = "phymeo-isolated-nvrtc-v1"
_HOOK_LOCK = threading.Lock()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_identity(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": digest(path.read_bytes())}


def publish(path, value):
    """Exclusive, durable publication. No overwriting evidence."""
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def check_identity(identity):
    for item in identity["files"]:
        if file_identity(item["path"]) != item:
            raise RuntimeError("Compiler dependency changed: " + item["path"])


def compile_program(api, source: bytes, options: list[str], event):
    """Own exactly one program and release it on every ordinary exit path."""

    def checked(result):
        if int(result[0]) != 0:
            raise RuntimeError("NVRTC API error " + str(result[0]))
        return result[1] if len(result) == 2 else result[1:]

    program = checked(api.nvrtcCreateProgram(source, b"kernel.cu", 0, [], []))
    try:
        event("created")
        encoded = [item.encode("utf-8") for item in options]
        event("compile_enter")
        result = api.nvrtcCompileProgram(program, len(encoded), encoded)
        event("compile_return", code=int(result[0]))
        if int(result[0]) != 0:
            size = checked(api.nvrtcGetProgramLogSize(program))
            log = bytearray(size)
            checked(api.nvrtcGetProgramLog(program, log))
            raise RuntimeError("NVRTC compilation failed: " + log.decode("utf-8", "replace"))
        size = checked(api.nvrtcGetCUBINSize(program))
        if size <= 0:
            raise RuntimeError("NVRTC produced empty cubin")
        cubin = bytearray(size)
        checked(api.nvrtcGetCUBIN(program, cubin))
        return bytes(cubin)
    finally:
        # A first-chance native fault is instead stopped by the supervisor;
        # Python finally cannot be claimed to have run after such a fault.
        try:
            event("destroy_enter")
        finally:
            checked(api.nvrtcDestroyProgram(program))
        event("destroy_return")


class IsolatedCompiler:
    """Content-addressed, immutable artifacts shared across TYX cache roots."""

    def __init__(self, root, identity, supervise, *, timeout=120, max_builds=512):
        if timeout <= 0 or max_builds <= 0:
            raise ValueError("Positive timeout and build limit required")
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.identity = identity
        check_identity(identity)
        self.supervise = supervise
        self.timeout = timeout
        self.max_builds = max_builds
        self.builds = self.hits = 0
        self.lock = threading.RLock()
        self.worker = Path(__file__).with_name("_nvrtc_worker.py")
        self.adapter_identity = [file_identity(__file__), file_identity(self.worker)]

    def _request(self, source, arch, options):
        if not isinstance(source, str) or not source or not isinstance(arch, str):
            raise ValueError("Nonempty CUDA source and architecture required")
        if not isinstance(options, (tuple, list)) or not all(isinstance(x, str) for x in options):
            raise ValueError("Exact ordered compiler options required")
        if f"--gpu-architecture={arch}" not in options:
            raise ValueError("Architecture differs from options")
        return dict(
            schema=SCHEMA,
            source_sha256=digest(source.encode("utf-8")),
            arch=arch,
            options=list(options),
            compiler=self.identity,
            adapter=self.adapter_identity,
        )

    @staticmethod
    def _validate_supervision(result):
        if (
            not result.get("debug_only_this_process")
            or not result.get("target_closed")
            or not result.get("target_success")
            or result.get("target_exit") != 0
            or result.get("fault") is not None
            or result.get("error") is not None
        ):
            raise RuntimeError("Supervised compiler did not close successfully")

    def _load(self, directory, request):
        if read_json(directory / "request.json") != request:
            raise RuntimeError("Cache request identity mismatch")
        if digest((directory / "source.cu").read_bytes()) != request["source_sha256"]:
            raise RuntimeError("Cache source identity mismatch")
        self._validate_supervision(read_json(directory / "capture/result.json"))
        receipt = read_json(directory / "receipt.json")
        manifest = read_json(directory / "manifest.json")
        data = (directory / "kernel.cubin").read_bytes()
        expected = dict(
            schema=SCHEMA,
            request_sha256=digest(canonical(request)),
            cubin_sha256=digest(data),
            receipt_sha256=digest(canonical(receipt)),
        )
        if manifest != expected or not data:
            raise RuntimeError("Cache artifact/manifest mismatch")
        if (
            receipt.get("request_sha256") != expected["request_sha256"]
            or receipt.get("cubin_sha256") != expected["cubin_sha256"]
            or receipt.get("compiler") != request["compiler"]
            or receipt.get("destroyed") is not True
        ):
            raise RuntimeError("Worker receipt mismatch")
        return data

    def compile(self, source, arch, options):
        with self.lock:
            if (self.root / "fatal.json").exists():
                raise RuntimeError("Compiler campaign stopped after native fault")
            request = self._request(source, arch, options)
            key = digest(canonical(request))
            directory = self.root / key
            if directory.exists():
                # Missing/failed manifests fail closed; never reclaim or retry.
                data = self._load(directory, request)
                self.hits += 1
                return data
            if self.builds >= self.max_builds:
                raise RuntimeError("Bounded compiler build limit reached")
            directory.mkdir()  # Cross-process exclusive attempt claim, retained forever.
            self.builds += 1
            with (directory / "source.cu").open("xb") as stream:
                stream.write(source.encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
            publish(directory / "request.json", request)
            command = [sys.executable, "-B", str(self.worker), "compile", str(directory)]
            result = self.supervise(command, directory / "capture", timeout=self.timeout)
            if result.get("fault") is not None:
                publish(self.root / "fatal.json", dict(key=key, result=result, retry=False))
            self._validate_supervision(result)
            receipt = read_json(directory / "receipt.json")
            data = (directory / "kernel.cubin").read_bytes()
            manifest = dict(
                schema=SCHEMA,
                request_sha256=digest(canonical(request)),
                cubin_sha256=digest(data),
                receipt_sha256=digest(canonical(receipt)),
            )
            publish(directory / "manifest.json", manifest)
            return self._load(directory, request)


def identify_compiler(root, nvrtc_dll, builtins_dll, supervise):
    """Identity discovery also runs under first-chance supervision, with no JIT."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    publish(
        root / "identity_request.json",
        dict(nvrtc=file_identity(nvrtc_dll), builtins=file_identity(builtins_dll)),
    )
    result = supervise(
        [
            sys.executable,
            "-B",
            str(Path(__file__).with_name("_nvrtc_worker.py")),
            "identity",
            str(root),
        ],
        root / "capture",
        timeout=120,
    )
    IsolatedCompiler._validate_supervision(result)
    identity = read_json(root / "identity.json")
    check_identity(identity)
    return identity


@contextmanager
def install_tyx_compiler(compiler, *, expected_runtime_sha256):
    """Process-wide opt-in hook; no concurrent/nested adapters or frozen edits."""
    from tyx.backends import cuda_runtime as runtime

    if not _HOOK_LOCK.acquire(blocking=False):
        raise RuntimeError("Another compiler adapter is installed")
    original = runtime._compile_to_cubin
    try:
        if file_identity(runtime.__file__)["sha256"] != expected_runtime_sha256:
            raise RuntimeError("Unqualified TYX compilation interface")
        if runtime.cuda_platform() != "nvidia":
            raise RuntimeError("Only the pinned NVIDIA interface is qualified")

        def compile_source(source, arch, *, fast_math=False):
            options = runtime._cuda_source_compile_options(source, arch, fast_math=fast_math)
            return compiler.compile(source, arch, options)

        runtime._compile_to_cubin = compile_source
        yield compiler
    finally:
        runtime._compile_to_cubin = original
        _HOOK_LOCK.release()
