import numpy as np
import pytest

from phymeo import DistanceConstraints, ParticleModel, ParticleState, Plane, StepInputs, XPBDSolver
from phymeo.sim import ModelBuilder
from phymeo.sim.solvers import SolverXPBD


def test_particle_scene_freezes_topology_and_keeps_device_out_of_physics():
    builder = ModelBuilder(gravity=(0, 0, 0))
    anchor = builder.add_particle((0, 0, 0), inverse_mass=0)
    mass = builder.add_particle((1, 0, 0), inverse_mass=1)
    other = ModelBuilder().add_particle((0, 0, 0), inverse_mass=1)
    with pytest.raises(ValueError, match="registered"):
        builder.add_distance_constraint(anchor, other, rest_length=1)
    before = builder.finalize()
    builder.add_distance_constraint(anchor, mass, rest_length=1)
    cpu, gpu = builder.finalize(), builder.finalize(device="cuda:0")
    assert cpu.fingerprint == gpu.fingerprint != before.fingerprint
    assert cpu.build_key != gpu.build_key
    assert len(before.particles.constraints.indices) == 0
    cpu.state().position.fill(10)
    np.testing.assert_array_equal(cpu.state().position[:, 0], [0, 1])
    np.testing.assert_array_equal(cpu.control().force, np.zeros((2, 3), np.float32))


@pytest.mark.tyx
def test_step_from_finalized_particle_scene(tyx_mode, tmp_path):
    if tyx_mode not in ("cpu_llvm", "cuda"):
        pytest.skip("public XPBD uses compiled CPU or CUDA modes")
    builder = ModelBuilder(gravity=(0, 0, -8))
    left = builder.add_particle((0, 0, 0), inverse_mass=1)
    right = builder.add_particle((1.25, 0, 0), inverse_mass=1)
    builder.add_distance_constraint(left, right, rest_length=1)
    model = builder.finalize(device="cpu" if tyx_mode == "cpu_llvm" else "cuda:0")
    with SolverXPBD(model, cache_root=tmp_path) as solver:
        out = model.state()
        result = solver.step(model.state(), out, model.control(), dt=0.125)
    assert all(result.accepted) and result.diagnostics["report"].backend == f"tyx:{tyx_mode}"
    np.testing.assert_allclose(out.position, [[0.125, 0, -0.125], [1.125, 0, -0.125]])
    np.testing.assert_allclose(out.velocity, [[1, 0, -1], [-1, 0, -1]])


def test_binding_rejects_unsupported_precision_and_device():
    with pytest.raises(ValueError, match="FP32"):
        SolverXPBD(ParticleModel(np.ones(2, dtype=np.float64)))
    with pytest.raises(ValueError, match="device"):
        SolverXPBD(ParticleModel(np.ones(2, dtype=np.float32)), device="cuda:1")


@pytest.mark.tyx
def test_public_solver_runs_all_four_tyx_kernels(tyx_mode, tmp_path, monkeypatch):
    if tyx_mode not in ("cpu_llvm", "cuda"):
        pytest.skip("public XPBD uses compiled CPU or CUDA modes")
    from phymeo.backends import _tyx_kernels

    def forbid_reference_step(*args, **kwargs):
        pytest.fail("unexpected NumPy reference solver step")

    monkeypatch.setattr(XPBDSolver, "step", forbid_reference_step)
    calls = []

    def trace(name, kernel):
        def launch(*args, **kwargs):
            calls.append((name, kwargs["mode"]))
            return kernel(*args, **kwargs)
        return launch

    names = ("integrate_particles", "project_distance_color", "project_y_plane",
             "reconstruct_particle_velocity")
    for name in names:
        monkeypatch.setattr(_tyx_kernels, name, trace(name, getattr(_tyx_kernels, name)))

    model = ParticleModel(np.array([1, 3], dtype=np.float32), np.zeros(3))
    state = ParticleState(np.array([[0, -0.25, 0], [2, -0.25, 0]], dtype=np.float32),
                          np.zeros((2, 3), dtype=np.float32))
    edges = DistanceConstraints(np.array([[0, 1]]), np.ones(1, dtype=np.float32),
                                np.zeros(1, dtype=np.float32))
    device = "cpu" if tyx_mode == "cpu_llvm" else "cuda:0"
    with SolverXPBD(model, constraints=edges, plane=Plane(0), device=device,
                    iterations=1, cache_root=tmp_path) as solver:
        out = state.copy()
        result = solver.step(state, out, StepInputs.zeros(2, dtype=np.float32), dt=0.25)
    assert all(result.accepted)
    assert result.diagnostics["report"].backend == f"tyx:{tyx_mode}"
    assert calls == [(name, tyx_mode) for name in names]
    np.testing.assert_allclose(out.position, [[0.25, 0, 0], [1.25, 0, 0]])
    np.testing.assert_allclose(out.velocity, [[1, 1, 0], [-3, 1, 0]])
