"""One fixed scalar diagnostic; never imported by the physics/training hot path."""

import hashlib
from pathlib import Path

from boundary_adapters import DriverBudget
from native_observer import Owners

NAMES = (
    "initialize",
    "center",
    "residuals",
    "evaluate",
    "assemble",
    "newton",
    "finalize",
    "recover",
)
ONE_SOLVE = (
    ["initialize", "center"]
    + [
        x
        for i in range(101)
        for x in (
            ["residuals", "evaluate", "assemble", "newton"]
            if i < 100
            else ["residuals", "evaluate", "assemble"]
        )
    ]
    + ["finalize", "recover"]
)
SEQUENCE = tuple(ONE_SOLVE * 2)
assert len(SEQUENCE) == 814


class ReusedOwners(Owners):
    """Reuse tokens only for the same living object and identical descriptor.

    No strong owner retention, no token reuse after GC or release, no larger cap.
    """

    def __init__(self):
        super().__init__()
        self.lookup = {}

    def register(self, owner, *, label, domain, address=None, nbytes=None):
        key = (id(owner), label, domain, address, nbytes)
        token = self.lookup.get(key)
        if token is not None:
            entry = self.entries[token]
            if entry["ref"]() is owner:
                if entry["released"]:
                    raise RuntimeError("Declared released owner reused")
                return token
        token = super().register(owner, label=label, domain=domain, address=address, nbytes=nbytes)
        self.lookup[key] = token
        return token


class ScalarArtifacts:
    def __init__(self, observer, stages, reader, check_identity, read_config, ready):
        if tuple(x["name"] for x in stages) != NAMES:
            raise ValueError("Exact eight stages required")
        self.observer, self.stages, self.reader = observer, stages, reader
        self.check_identity, self.read_config, self.ready = check_identity, read_config, ready
        self.index = 0
        self.current = None

    def compile(self, source, arch, options):
        if self.index >= 8:
            raise RuntimeError("No further artifact reads authorized")
        stage = self.stages[self.index]
        self.current = stage["name"]
        digest = hashlib.sha256(source.encode()).hexdigest()
        if (
            arch != "sm_120"
            or list(options) != ["--gpu-architecture=sm_120"]
            or digest != stage["source_sha256"]
        ):
            raise ValueError("Unregistered generated source/target/options")
        if not self.ready(self.index):
            raise RuntimeError("Prior launch/module sequence incomplete")
        self.observer.journal.write(
            "scalar_source",
            stage=self.current,
            index=self.index,
            source_sha256=digest,
            source_bytes=len(source.encode()),
        )
        self.observer.call(
            "identity.pre." + self.current, self.check_identity, self.reader.identity
        )
        self.observer.call(
            "identity.adapter." + self.current, self.check_identity, {"files": self.reader.adapter}
        )
        if self.read_config() != self.reader.config:
            raise RuntimeError("Compiler configuration changed")
        request = self.reader._request(source, arch, options)
        if request != stage["request"]:
            raise RuntimeError("Request differs")
        data = self.observer.call(
            "artifact.readonly_load." + self.current,
            self.reader._load,
            Path(stage["folder"]),
            request,
        )
        if hashlib.sha256(data).hexdigest() != stage["cubin_sha256"]:
            raise RuntimeError("Cubin differs")
        self.index += 1
        self.observer.journal.write(
            "scalar_artifact_returned", stage=self.current, cubin_sha256=stage["cubin_sha256"]
        )
        return data


class ScalarBudget(DriverBudget):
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
        if tuple(x["name"] for x in stages) != NAMES:
            raise ValueError("Exact scalar stages required")
        super().__init__(observer, calls=10000, allocations=47, bytes_cap=608)
        self.stages = stages
        self.modules = {}
        self.functions = {}
        self.module_attempts = self.launch_attempts = self.launch_returns = 0
        self.active_launch = None

    def ready(self, index):
        # New modules only appear at first use in the fixed first solve.
        first = SEQUENCE.index(NAMES[index]) if index < 8 else 407
        return (
            self.module_attempts == len(self.modules) == len(self.functions) == index
            and self.launch_attempts == self.launch_returns == first
        )

    def factory(self, name):
        core_factory = super().factory(name)

        def build(original):
            core = core_factory(original)

            def wrapped(*args, **kwargs):
                if kwargs:
                    raise ValueError("Positional driver arguments required")
                if name == "cuModuleLoadData":
                    if self.module_attempts >= 8 or len(args) != 1:
                        raise RuntimeError("Module cap")
                    stage = self.stages[self.module_attempts]
                    if (
                        type(args[0]) not in (bytes, bytearray)
                        or hashlib.sha256(args[0]).hexdigest() != stage["cubin_sha256"]
                    ):
                        raise ValueError("Wrong cubin")
                    if not self.ready(self.module_attempts):
                        raise RuntimeError("Unexpected module timing")
                    self.observer.journal.write(
                        "module_attempt",
                        index=self.module_attempts,
                        stage=stage["name"],
                        cubin_sha256=stage["cubin_sha256"],
                    )
                    self.module_attempts += 1
                elif name == "cuModuleGetFunction":
                    if len(args) != 2 or int(args[0]) not in self.modules:
                        raise ValueError("Unknown module")
                    stage = self.modules[int(args[0])]
                    if args[1] != ("tyx_" + stage["name"]).encode():
                        raise ValueError("Wrong symbol")
                elif name == "cuModuleUnload":
                    if len(args) != 1 or int(args[0]) not in self.modules:
                        raise ValueError("Unknown/double unload")
                elif name == "cuLaunchKernel":
                    if self.launch_attempts >= len(SEQUENCE) or self.active_launch is None:
                        raise RuntimeError("Launch cap or missing owner")
                    values = tuple(int(x) for x in args)
                    stage = self.functions.get(values[0]) if values else None
                    if (
                        values != self.active_launch
                        or len(values) != 11
                        or values[8] != 0
                        or values[10] != 0
                        or stage != SEQUENCE[self.launch_attempts]
                    ):
                        raise ValueError("Actual prepared launch/sequence mismatch")
                    self.observer.journal.write(
                        "launch_attempt", index=self.launch_attempts, stage=stage, parameters=values
                    )
                    self.launch_attempts += 1
                result = core(*args, **kwargs)
                if int(result[0]) == 0:
                    if name == "cuModuleLoadData":
                        pointer = int(result[1])
                        if pointer in self.modules:
                            raise RuntimeError("Live module reused")
                        self.modules[pointer] = stage
                    elif name == "cuModuleGetFunction":
                        pointer = int(result[1])
                        if pointer in self.functions:
                            raise RuntimeError("Live function reused")
                        self.functions[pointer] = stage["name"]
                    elif name == "cuModuleUnload":
                        del self.modules[int(args[0])]
                    elif name == "cuLaunchKernel":
                        self.launch_returns += 1
                        self.observer.journal.write("launch_returned", count=self.launch_returns)
                return result

            return wrapped

        return build


def expect_rejection(operation, text, budget):
    """Expected software rejections cannot spend driver budget or poison Observer."""
    before = (budget.charged, budget.launch_attempts, budget.allocations)
    try:
        operation()
    except RuntimeError as exc:
        if text not in str(exc):
            raise
    else:
        raise AssertionError("Expected rejection absent: " + text)
    if (budget.charged, budget.launch_attempts, budget.allocations) != before:
        raise AssertionError("Rejected operation touched CUDA")
