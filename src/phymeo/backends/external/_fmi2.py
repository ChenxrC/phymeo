"""Optional reference adapter for explicitly restartable FMI 2.0 Co-Simulation models."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from ...core.capabilities import Capabilities
from ...core.validation import finite_real
from . import ExternalResult, FileAdapter
from ._metadata import canonical_unit
from ._metadata import variables as variable_names


@dataclass(frozen=True, slots=True)
class _Real:
    name: str
    ref: int
    unit: str | None


def restartable(cls, resource, state):
    try:
        from fmpy import read_model_description
    except ImportError as exc:
        raise ImportError("FMI.restartable requires the optional fmpy package") from exc

    if not isinstance(state, Mapping) or len(set(state.values())) != len(state):
        raise ValueError("map each state output to a distinct initialization parameter")
    path = Path(resource).resolve()
    data = path.read_bytes()
    md = read_model_description(BytesIO(data))
    cs = md.coSimulation
    if md.fmiVersion != "2.0" or cs is None or cs.canBeInstantiatedOnlyOncePerProcess:
        raise ValueError("expected a re-instantiable FMI 2.0 Co-Simulation model")
    # The manifest can rule out an incomplete mapping, but cannot prove that
    # a model exposes every discrete state or internal solver history.
    if md.numberOfContinuousStates and len(state) < md.numberOfContinuousStates:
        raise ValueError(f"FMU declares {md.numberOfContinuousStates} continuous states to restore")
    variables = {v.name: v for v in md.modelVariables}

    def real(name, causality):
        v = variables.get(name)
        if v is None or v.causality != causality or v.type != "Real":
            raise ValueError(f"{name}: expected a Real {causality} in {path.name}")
        unit = v.unit or getattr(v.declaredType, "unit", None)
        return _Real(name, v.valueReference, canonical_unit(unit))

    initial = []
    for output, parameter in sorted(state.items()):
        y, p = real(output, "output"), real(parameter, "parameter")
        value = variables[parameter].start
        if y.unit != p.unit or value is None:
            raise ValueError(f"{parameter} needs a start value and the same unit as {output}")
        initial.append((output, p.ref, finite_real(float(value), parameter)))

    adapter = _RestartableFMI2(
        sha256(data).hexdigest(),
        md.guid,
        cs.modelIdentifier,
        tuple(initial),
        tuple(real(v.name, "input") for v in md.modelVariables if v.causality == "input"),
        tuple(
            real(v.name, "output")
            for v in md.modelVariables
            if v.causality == "output" and v.type == "Real"
        ),
        # Evaluation recreates the FMU from explicit memory. No live FMU
        # state handles or derivative functions are exposed by this adapter.
        capabilities=Capabilities(
            variable_dt=cs.canHandleVariableCommunicationStepSize,
            substepping=True,
            trial_step=True,
            rollback=True,
            reset=True,
        ),
    )
    return cls(str(path), adapter=adapter)


@dataclass(frozen=True, slots=True)
class _RestartableFMI2(FileAdapter):
    digest: str
    guid: str
    identifier: str
    initial: tuple[tuple[str, int, float], ...]
    inputs: tuple[_Real, ...]
    outputs: tuple[_Real, ...]
    capabilities: Capabilities

    def port_metadata(self, resource):
        # Use the same declarations and type aliases as the bound FMU, without rereading the ZIP.
        return {
            "inputs": {v.name: v.unit for v in self.inputs},
            "outputs": {v.name: v.unit for v in self.outputs},
        }

    def validate(self, resource, descriptor):
        for direction, variables, ports in (
            ("input", self.inputs, descriptor.inputs),
            ("output", self.outputs, descriptor.outputs),
        ):
            names = {v.name for v in variables}
            for p in ports.values():
                for name in variable_names(p):
                    if name not in names:
                        raise ValueError(f"expected FMU Real {direction} {name!r}")
            if (
                direction == "input"
                and {n for p in ports.values() for n in variable_names(p)} != names
            ):
                raise ValueError("bind all FMU inputs explicitly")

    def initial_memory(self, resource):
        return (0.0, *(value for _, _, value in self.initial))

    def evaluate(self, resource, inputs, memory, dt):
        from fmpy import extract
        from fmpy.fmi2 import FMU2Slave

        data = Path(resource).read_bytes()
        if sha256(data).hexdigest() != self.digest:
            raise ValueError("FMU changed after binding")
        time, *values = memory
        # A fresh instance keeps retries and separate worlds independent, even for
        # FMUs that cannot serialize internal state. Only explicit state is restored.
        with TemporaryDirectory() as directory:
            extract(BytesIO(data), unzipdir=directory)
            slave = FMU2Slave(
                guid=self.guid, modelIdentifier=self.identifier, unzipDirectory=directory
            )
            try:
                slave.instantiate()
                slave.setupExperiment(startTime=time, stopTime=time + dt)
                if values:
                    slave.setReal([ref for _, ref, _ in self.initial], values)
                slave.enterInitializationMode()
                if self.inputs:
                    slave.setReal(
                        [v.ref for v in self.inputs], [inputs[v.name] for v in self.inputs]
                    )
                slave.exitInitializationMode()
                slave.doStep(currentCommunicationPoint=time, communicationStepSize=dt)
                readings = slave.getReal([v.ref for v in self.outputs])
                outputs = dict(zip((v.name for v in self.outputs), readings, strict=True))
                slave.terminate()
            finally:
                if slave.component is not None:
                    slave.freeInstance()
                else:
                    slave.freeLibrary()
        return ExternalResult(outputs, (time + dt, *(outputs[k] for k, _, _ in self.initial)))
