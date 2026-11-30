"""Explicit offline CUDA-to-cubin adapter; no implicit NVRTC fallback or retries.

Reuse install_tyx_compiler only after this backend's independent qualification.
Physics, generated source and launch interface are unchanged. Compiler identity
and floating-point mode are distinct from the NVRTC artifact namespace.
"""

from __future__ import annotations

import json
import os
import struct
import threading
import uuid
from pathlib import Path

from .nvrtc_isolation import canonical, check_identity, digest, file_identity, publish, read_json

SCHEMA = "phymeo-offline-nvcc-v1"
FLAGS = (
    "--cubin",
    "--use-local-env",
    "--std=c++17",
    "--ftz=false",
    "--prec-div=true",
    "--prec-sqrt=true",
    "--fmad=true",
)
ENVIRONMENT_KEYS = frozenset(
    {
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATH",
        "PATHEXT",
        "INCLUDE",
        "LIB",
        "LIBPATH",
        "VCTOOLSINSTALLDIR",
        "VSINSTALLDIR",
        "WINDOWSSDKDIR",
        "WINDOWSSDKVERSION",
        "VCTOOLSVERSION",
        "VSCMD_ARG_TGT_ARCH",
    }
)


def validate_tree(result, *, require_success=True, suppressed_telemetry=()):
    rows = result.get("processes", [])
    if (
        result.get("schema") != "phymeo-compiler-tree-v1"
        or result.get("debug_process_tree") is not True
        or result.get("job_before_resume") is not True
        or result.get("target_closed") is not True
        or result.get("job_active") != 0
        or result.get("job_total") != len(rows)
        or result.get("observed_processes") != len(rows)
        or not rows
        or result.get("fault") is not None
        or result.get("error") is not None
        or any(
            not x.get("closed")
            or not x.get("event_exit")
            or not x.get("created")
            or x.get("exit_code") != x.get("handle_exit")
            or not x.get("image")
            for x in rows
        )
        or any("image" not in x for x in result.get("modules", []))
    ):
        raise RuntimeError("Incomplete or failed compiler tree evidence")
    roots = [x for x in rows if x["pid"] == result.get("root_pid")]
    if len(roots) != 1 or roots[0]["exit_code"] != result.get("root_exit"):
        raise RuntimeError("Root creation/exit evidence mismatch")
    if len({(x["pid"], x["created"]) for x in rows}) != len(rows):
        raise RuntimeError("Duplicate process identity")
    if result.get("suppressed_telemetry_policy", []) != list(suppressed_telemetry):
        raise RuntimeError("Unregistered auxiliary process policy")
    for row in rows:
        if row.get("suppressed_telemetry") and (
            row["image"] not in suppressed_telemetry
            or Path(row["image"]["path"]).name.lower() != "vctip.exe"
            or not row.get("suppressed_at_creation")
            or row["exit_code"] != 0xE0560004
            or row["pid"] == result["root_pid"]
        ):
            raise RuntimeError("Invalid auxiliary suppression evidence")
    if require_success and (
        result.get("target_success") is not True
        or result["root_exit"] != 0
        or any(x["exit_code"] != (0xE0560004 if x.get("suppressed_telemetry") else 0) for x in rows)
    ):
        raise RuntimeError("Compiler or child returned nonzero")


def validate_cubin(data):
    # A container check only, not GPU execution or numerical qualification.
    if (
        len(data) < 64
        or data[:7] != b"\x7fELF\x02\x01\x01"
        or struct.unpack_from("<H", data, 18)[0] != 190
    ):
        raise RuntimeError("Compiler output is not an ELF64 CUDA cubin")


class OfflineCompiler:
    def __init__(
        self, root, identity, supervise, *, nvcc, host_bin, environment, max_builds=3, timeout=120
    ):
        if max_builds <= 0 or timeout <= 0:
            raise ValueError("Positive compiler bounds required")
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.identity = json.loads(json.dumps(identity))
        check_identity(self.identity)
        self.nvcc = str(Path(nvcc).resolve(strict=True))
        self.host_bin = str(Path(host_bin).resolve(strict=True))
        files = {str(Path(x["path"]).resolve()): x["sha256"] for x in self.identity["files"]}
        self.suppressed_telemetry = self.identity.get("suppressed_telemetry", [])
        for item in self.suppressed_telemetry:
            if (
                Path(item["path"]).name.lower() != "vctip.exe"
                or files.get(str(Path(item["path"]).resolve())) != item["sha256"]
            ):
                raise ValueError("Unpinned telemetry exception")
        for executable in (self.nvcc, str(Path(self.host_bin) / "cl.exe")):
            if executable not in files or file_identity(executable)["sha256"] != files[executable]:
                raise ValueError("Compiler executable absent from pinned identity")
        self.environment = {k.upper(): v for k, v in environment.items()}
        if (
            len(self.environment) != len(environment)
            or not set(self.environment) <= ENVIRONMENT_KEYS
        ):
            raise ValueError("Unregistered compiler environment/options")
        if not all(isinstance(v, str) and "\0" not in v for v in self.environment.values()):
            raise ValueError("Invalid compiler environment")
        if not self.environment.get("PATH") or not self.environment.get("INCLUDE"):
            raise ValueError("Preconfigured MSVC PATH and INCLUDE required")
        self.supervise = supervise
        self.max_builds, self.timeout = max_builds, timeout
        self.lock = threading.RLock()
        self.builds = self.hits = 0
        self.adapter = [
            file_identity(__file__),
            file_identity(Path(__file__).with_name("windows_compiler_tree.py")),
            file_identity(Path(__file__).with_name("_compiler_winapi.py")),
        ]
        metadata = dict(
            schema=SCHEMA,
            identity=self.identity,
            adapter=self.adapter,
            nvcc=self.nvcc,
            host_bin=self.host_bin,
            environment=self.environment,
            flags=FLAGS,
            max_builds=max_builds,
            timeout=timeout,
        )
        self.config = json.loads(json.dumps(metadata))
        if (self.root / "compiler.json").exists():
            if read_json(self.root / "compiler.json") != self.config:
                raise RuntimeError("Compiler campaign configuration differs")
        else:
            publish(self.root / "compiler.json", self.config)

    def _request(self, source, arch, options):
        if not isinstance(source, str) or not source or "\0" in source:
            raise ValueError("Nonempty unmodified CUDA text required")
        if arch != "sm_120" or list(options) != ["--gpu-architecture=sm_120"]:
            raise ValueError("Only explicitly qualified architecture/options supported")
        return dict(
            schema=SCHEMA,
            source_sha256=digest(source.encode()),
            arch=arch,
            options=list(options),
            compiler_sha256=digest(canonical(self.config)),
        )

    def _command(self, folder, arch):
        return [
            self.nvcc,
            *FLAGS,
            f"--gpu-architecture={arch}",
            "--compiler-bindir",
            self.host_bin,
            "--output-file",
            str(folder / "kernel.cubin"),
            str(folder / "source.cu"),
        ]

    def _load(self, folder, request):
        check_identity(self.identity)
        if read_json(folder / "request.json") != request:
            raise RuntimeError("Compiler request mismatch")
        if digest((folder / "source.cu").read_bytes()) != request["source_sha256"]:
            raise RuntimeError("Compiler source changed")
        result = read_json(folder / "capture/result.json")
        validate_tree(result, suppressed_telemetry=self.suppressed_telemetry)
        receipt = read_json(folder / "receipt.json")
        if receipt["command"] != self._command(folder, request["arch"]):
            raise RuntimeError("Compiler argv changed")
        env = {**self.environment, "TEMP": str(folder / "tmp"), "TMP": str(folder / "tmp")}
        if receipt["environment"] != env or receipt["cwd"] != str(folder):
            raise RuntimeError("Compiler execution environment changed")
        for item in result["processes"] + result["modules"]:
            if file_identity(item["image"]["path"]) != item["image"]:
                raise RuntimeError("Observed compiler dependency changed")
        data = (folder / "kernel.cubin").read_bytes()
        validate_cubin(data)
        expected = dict(
            schema=SCHEMA,
            request_sha256=digest(canonical(request)),
            receipt_sha256=digest(canonical(receipt)),
            result_sha256=digest(canonical(result)),
            cubin_sha256=digest(data),
        )
        if read_json(folder / "manifest.json") != expected:
            raise RuntimeError("Compiler artifact/receipt changed")
        return data

    def compile(self, source, arch, options):
        # Serialize independent processes too. An interrupted owner's claim is
        # never automatically reclaimed; completed owners remove only their token.
        with self.lock:
            claim = self.root / "active_claim.json"
            token = dict(pid=os.getpid(), token=uuid.uuid4().hex)
            publish(claim, token)
            try:
                return self._compile_owned(source, arch, options)
            finally:
                if read_json(claim) != token:
                    raise RuntimeError("Compiler ownership claim changed")
                claim.unlink()

    def _compile_owned(self, source, arch, options):
        with self.lock:
            if (self.root / "fatal.json").exists():
                raise RuntimeError("Compiler campaign stopped; no automatic retry")
            check_identity(self.identity)
            check_identity({"files": self.adapter})
            if read_json(self.root / "compiler.json") != self.config:
                raise RuntimeError("Compiler configuration changed")
            request = self._request(source, arch, options)
            key = digest(canonical(request))
            folder = self.root / key
            if folder.exists():
                data = self._load(folder, request)
                self.hits += 1
                return data
            claimed = [p for p in self.root.iterdir() if len(p.name) == 64 and p.is_dir()]
            if len(claimed) >= self.max_builds:
                raise RuntimeError("Persistent compiler attempt limit reached")
            folder.mkdir()  # Exclusive attempt; no stale lock reclamation.
            self.builds += 1
            (folder / "tmp").mkdir()
            with (folder / "source.cu").open("xb") as stream:
                stream.write(source.encode())
                stream.flush()
                os.fsync(stream.fileno())
            publish(folder / "request.json", request)
            command = self._command(folder, arch)
            env = {**self.environment, "TEMP": str(folder / "tmp"), "TMP": str(folder / "tmp")}
            receipt = dict(command=command, environment=env, cwd=str(folder))
            publish(folder / "receipt.json", receipt)
            try:
                result = self.supervise(
                    command, folder / "capture", env=env, cwd=str(folder), timeout=self.timeout
                )
                validate_tree(
                    result, require_success=False, suppressed_telemetry=self.suppressed_telemetry
                )
            except BaseException as exc:
                publish(
                    self.root / "fatal.json", dict(key=key, reason=str(exc), automatic_retry=False)
                )
                raise
            # Ordinary syntax rejection does not retry this attempt or poison unrelated sources.
            validate_tree(result, suppressed_telemetry=self.suppressed_telemetry)
            data = (folder / "kernel.cubin").read_bytes()
            validate_cubin(data)
            manifest = dict(
                schema=SCHEMA,
                request_sha256=digest(canonical(request)),
                receipt_sha256=digest(canonical(receipt)),
                result_sha256=digest(canonical(result)),
                cubin_sha256=digest(data),
            )
            publish(folder / "manifest.json", manifest)
            return self._load(folder, request)
