"""Opt-in four-launch diagnostic; no imports of the engine or CUDA.

The caller supplies the original read-only OfflineCompiler methods. This adapter
never acquires a compiler claim, invokes a compiler, or writes the old cache.
"""

import hashlib
import os
from pathlib import Path

from boundary_adapters import DriverBudget, caused_by


class BoundaryStop(Exception):
    pass


class ArtifactPrefix:
    def __init__(self, observer, stages, reader, check_identity, read_config, ready):
        if [x["name"] for x in stages] != [
            "initialize",
            "center",
            "residuals",
            "evaluate",
            "assemble",
        ]:
            raise ValueError("Exact five-stage diagnostic required")
        self.observer, self.stages, self.reader = observer, stages, reader
        self.check_identity, self.read_config, self.ready = check_identity, read_config, ready
        self.index = 0
        self.current = None
        self.stop = BoundaryStop("registered assemble identity boundary")
        self.reached = False

    def compile(self, source, arch, options):
        if self.index >= len(self.stages) or self.reached:
            raise RuntimeError("Prefix compiler boundary already consumed")
        stage = self.stages[self.index]
        self.current = stage["name"]
        if arch != "sm_120" or list(options) != ["--gpu-architecture=sm_120"]:
            raise ValueError("Unregistered CUDA target/options")
        digest = hashlib.sha256(source.encode()).hexdigest()
        if digest != stage["source_sha256"]:
            raise ValueError("Generated source differs at " + self.current)
        self.observer.journal.write(
            "prefix_source",
            stage=self.current,
            source_sha256=digest,
            source_bytes=len(source.encode()),
            index=self.index,
        )
        if not self.ready(self.index):
            raise RuntimeError("Prior module/launch sequence incomplete")
        # The exact original function and all files remain checked. Per-file
        # logging is selected by the worker only for this last, faulted phase.
        self.observer.call(
            "identity.pre." + self.current, self.check_identity, self.reader.identity
        )
        if self.current == "assemble":
            self.reached = True
            self.observer.journal.write("assemble_identity_completed", prior_launches=4)
            raise self.stop
        self.observer.call(
            "identity.adapter." + self.current, self.check_identity, {"files": self.reader.adapter}
        )
        if self.read_config() != self.reader.config:
            raise RuntimeError("Original compiler configuration changed")
        request = self.reader._request(source, arch, options)
        if request != stage["request"]:
            raise RuntimeError("Original request identity differs")
        # Original _load checks the full identity again, compiler tree, receipt,
        # observed dependencies, command/environment and cubin manifest.
        data = self.observer.call(
            "artifact.readonly_load." + self.current,
            self.reader._load,
            Path(stage["folder"]),
            request,
        )
        if hashlib.sha256(data).hexdigest() != stage["cubin_sha256"]:
            raise RuntimeError("Pinned cubin differs")
        self.index += 1
        self.observer.journal.write(
            "prefix_artifact_returned", stage=self.current, cubin_sha256=stage["cubin_sha256"]
        )
        return data


class FourLaunchBudget(DriverBudget):
    ALLOWED = DriverBudget.ALLOWED | frozenset(
        {
            "cuModuleLoadData",
            "cuModuleGetFunction",
            "cuModuleUnload",
            "cuFuncGetAttribute",
            "cuOccupancyMaxActiveBlocksPerMultiprocessor",
            "cuLaunchKernel",
        }
    )

    def __init__(self, observer, stages):
        super().__init__(observer, calls=2048, allocations=47, bytes_cap=65536)
        self.stages = stages[:4]
        self.module_attempts = self.launch_attempts = self.launch_returns = 0
        self.modules, self.functions = {}, {}
        self.active_launch = None

    def ready(self, index):
        return (
            self.module_attempts == self.launch_attempts == self.launch_returns == index
            and len(self.modules) == index
            and len(self.functions) == index
        )

    def factory(self, name):
        core_factory = super().factory(name)

        def build(original):
            core = core_factory(original)

            def wrapped(*args, **kwargs):
                if name == "cuModuleLoadData":
                    if self.module_attempts >= 4 or len(args) != 1:
                        raise RuntimeError("Module load cap")
                    stage = self.stages[self.module_attempts]
                    if (
                        type(args[0]) not in (bytes, bytearray)
                        or hashlib.sha256(args[0]).hexdigest() != stage["cubin_sha256"]
                    ):
                        raise ValueError("Module payload differs")
                    self.observer.journal.write(
                        "module_attempt",
                        index=self.module_attempts,
                        stage=stage["name"],
                        cubin_sha256=stage["cubin_sha256"],
                    )
                    self.module_attempts += 1
                elif name == "cuModuleGetFunction":
                    module = int(args[0])
                    if module not in self.modules:
                        raise ValueError("Unknown module")
                    stage = self.modules[module]
                    if args[1] != ("tyx_" + stage["name"]).encode():
                        raise ValueError("Wrong module symbol")
                elif name == "cuModuleUnload":
                    if int(args[0]) not in self.modules:
                        raise ValueError("Unknown/double module unload")
                elif name == "cuLaunchKernel":
                    if self.launch_attempts >= 4 or self.active_launch is None:
                        raise RuntimeError("Launch cap or missing current parameter owner")
                    values = tuple(int(x) for x in args)
                    expected = self.active_launch
                    stage = self.functions.get(values[0])
                    if (
                        values != expected
                        or stage != self.stages[self.launch_attempts]["name"]
                        or len(values) != 11
                        or values[8] != 0
                        or values[10] != 0
                    ):
                        raise ValueError("Kernel call differs from actual prepared owner")
                    self.observer.journal.write(
                        "launch_attempt", index=self.launch_attempts, stage=stage, parameters=values
                    )
                    self.launch_attempts += 1
                result = core(*args, **kwargs)
                if int(result[0]) == 0:
                    if name == "cuModuleLoadData":
                        pointer = int(result[1])
                        if pointer in self.modules:
                            raise RuntimeError("Live module handle reused")
                        self.modules[pointer] = stage
                    elif name == "cuModuleGetFunction":
                        pointer = int(result[1])
                        if pointer in self.functions:
                            raise RuntimeError("Live function handle reused")
                        self.functions[pointer] = stage["name"]
                    elif name == "cuModuleUnload":
                        del self.modules[int(args[0])]
                    elif name == "cuLaunchKernel":
                        self.launch_returns += 1
                        self.observer.journal.write("launch_returned", count=self.launch_returns)
                return result

            return wrapped

        return build


def solve_to_boundary(observer, operation, prefix):
    """Catch the exact planned stop inside Observer.call, keeping it healthy."""

    def run():
        try:
            operation()
        except BaseException as exc:
            if caused_by(exc, prefix.stop) and prefix.reached and prefix.index == 4:
                observer.journal.write("planned_stop_caught", wrapped_type=type(exc).__name__)
                return "assemble_identity_complete"
            raise
        raise RuntimeError("Unexpected full solve completion")

    return observer.call("scalar.prefix_until_assemble", run)


def durable_exit(snapshot, close_journals, code, *, exit_fn=os._exit):
    """No Python finalizers or hook restoration after the durable terminal record.

    Must be invoked INSIDE the installed hook scope. Failure to save/close changes
    the exit status; the outer supervisor still retains its event/fault evidence.
    """
    result = int(code)
    try:
        snapshot()
    except BaseException:
        result = 121
    try:
        close_journals()
    except BaseException:
        result = 122
    exit_fn(result)
    raise RuntimeError("Hard-exit callback unexpectedly returned")
