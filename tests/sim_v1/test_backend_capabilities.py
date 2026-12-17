"""Capability declarations apply to the queried layer and specific resource."""

from dataclasses import FrozenInstanceError, asdict, dataclass, replace
from pathlib import Path

import pytest

from phymeo import actuation as ac
from phymeo import sim
from phymeo.backends import Capabilities
from phymeo.backends.phycore_runtime import PhyCoreRuntime


def test_capabilities_are_strict_frozen_and_opt_in():
    assert ac.Capabilities is ac.backends.Capabilities is Capabilities
    flags = Capabilities()
    assert asdict(flags) == dict.fromkeys(
        (
            "variable_dt",
            "substepping",
            "checkpoint",
            "restore",
            "trial_step",
            "rollback",
            "reset",
            "directional_derivative",
            "jacobian",
        ),
        False,
    )
    with pytest.raises(FrozenInstanceError):
        flags.rollback = True
    for field in asdict(flags):
        with pytest.raises(TypeError, match=field):
            Capabilities(**{field: 1})


def test_builtin_drive_capabilities_without_loading_a_device():
    for backend in (ac.Host(), ac.NativeTYX(), ac.NativeTYX("cuda:0")):
        assert backend.capabilities == Capabilities(
            variable_dt=True, substepping=True, trial_step=True, rollback=True, reset=True
        )
    assert ac.Actuator().capabilities == ac.Host().capabilities
    dc = ac.Actuator(model=ac.DCMotor(kt=0.2, resistance=2, supply_voltage=24))
    assert dc.capabilities == ac.NativeTYX().capabilities


@dataclass(frozen=True, slots=True)
class MotorAdapter(ac.FileAdapter):
    capabilities = Capabilities(variable_dt=True, substepping=True, trial_step=True, rollback=True)

    def capabilities_for(self, resource):
        if resource == "advanced":
            return replace(
                self.capabilities,
                checkpoint=True,
                restore=True,
                reset=True,
                directional_derivative=True,
                jacobian=True,
            )
        return self.capabilities

    def validate(self, resource, descriptor):
        pass

    def evaluate(self, resource, inputs, memory, dt):
        return ac.ExternalResult({"T": 1.0})


def motor(backend, **options):
    return ac.ExternalModel(
        type_id="test.motor",
        backend=backend,
        mechanical_port=ac.RotationalPort(),
        inputs={},
        outputs={"effort": ac.OutputPort("T", "N*m")},
        **options,
    )


@pytest.mark.parametrize("binding", [ac.FMI, ac.MRDF, ac.CustomDLL])
def test_resource_capabilities_and_per_model_fixed_dt(binding):
    adapter = MotorAdapter()
    basic = binding("basic", adapter=adapter)
    advanced = binding("advanced", adapter=adapter)
    assert binding("unbound").capabilities == Capabilities()
    assert basic.capabilities == adapter.capabilities
    assert not basic.capabilities.jacobian
    assert all(asdict(advanced.capabilities).values())
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    arm = b.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    joint = b.lookup(arm, "joint", "yaw")
    fixed = b.add_actuator(model=motor(advanced, fixed_dt=0.001), joint=joint)
    variable = b.add_actuator(model=motor(advanced), joint=joint)
    m = b.finalize()
    assert fixed.backend == ac.Host()
    assert fixed.capabilities == replace(advanced.capabilities, variable_dt=False)
    assert variable.capabilities == advanced.capabilities
    assert variable.capabilities.variable_dt
    a, out, u = m.state(), m.state(), m.control()
    with pytest.raises(ValueError, match="requires dt"):
        fixed.step(a, out, u, dt=0.002)
    variable.step(a, out, u, dt=0.002)
    assert out.actuator(variable).time == 0.002
    u.clear_actuation()


def test_external_backend_declarations_and_invalid_adapter():
    class CustomMotor(ac.ExternalBackend):
        capabilities = Capabilities(directional_derivative=True)

        def evaluate(self, inputs, memory, dt):
            return ac.ExternalResult({"T": 0.0})

    class BadAdapter(MotorAdapter):
        def capabilities_for(self, resource):
            return {"rollback": True}

    assert ac.Actuator(model=motor(CustomMotor())).capabilities == CustomMotor.capabilities
    b = sim.ModelBuilder()
    arm = b.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    b.add_actuator(
        model=motor(ac.MRDF("bad", adapter=BadAdapter())), joint=b.lookup(arm, "joint", "yaw")
    )
    with pytest.raises(TypeError, match="must return Capabilities"):
        b.finalize()


def test_solver_reports_only_the_operations_exposed_at_its_own_boundary():
    assert PhyCoreRuntime.capabilities == Capabilities(
        substepping=True, trial_step=True, rollback=True, reset=True
    )
    assert sim.solvers.SolverPhyCore.capabilities == PhyCoreRuntime.capabilities
    assert sim.solvers.SolverMuJoCo.capabilities == Capabilities(substepping=True, reset=True)
    for solver in (sim.solvers.SolverArticulation, sim.SolverHostWorlds):
        assert solver.capabilities == Capabilities(variable_dt=True, reset=True)
    cloth = sim.CoupledClothSolver.capabilities
    assert cloth.checkpoint and cloth.restore
    assert not cloth.trial_step and not cloth.rollback


@pytest.mark.tyx
def test_phycore_cpu_runtime_has_the_same_candidate_contract():
    pytest.importorskip("tyx")
    from phymeo.backends.phycore_cpu_runtime import PhyCoreCpuRuntime

    assert PhyCoreCpuRuntime.capabilities == PhyCoreRuntime.capabilities
