"""H01: original displayed HOST code and additive public read/export contracts."""

from dataclasses import replace
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import phymeo as ph
from phymeo import sim


FIXTURES = Path(__file__).with_name("h01")


def selected_world_model():
    identity = sim.BuilderIdentity()
    first = sim.AssetRecord({}, "first", "a" * 64, 2, 1)
    second = sim.AssetRecord({}, "second", "b" * 64, 3, 2)
    rows = (
        sim.ModelInstance(sim.AssetHandle(identity, 17, 0, "first"), first,
                          [1, 2], [10], [], [], []),
        sim.ModelInstance(sim.AssetHandle(identity, 3, 1, "second"), second,
                          [3, 4, 5], [20, 30], [], [], []),
    )
    return sim.Model(identity, (17, 99, 3), rows)


def test_root_exports_are_aliases_and_keep_legacy_solver_package():
    import phymeo.solvers as legacy
    from phymeo.solvers.semi_implicit import SemiImplicitSolver

    assert ph.solvers is legacy and legacy.__name__ == "phymeo.solvers"
    assert hasattr(legacy, "__path__")
    assert legacy.SolverArticulation is sim.solvers.SolverArticulation
    assert legacy.SolverMuJoCo is sim.solvers.SolverMuJoCo
    assert ph.SemiImplicitSolver is SemiImplicitSolver
    for name in ("ModelBuilder", "Model", "State", "StateSnapshot", "Control", "SolverOptions",
                 "Box", "Shape", "RigidBody", "ExplicitMass", "ShapeMass"):
        assert getattr(ph, name) is getattr(sim, name)
        assert name in ph.__all__ and name in dir(ph)
    with pytest.raises(AttributeError):
        getattr(ph, "unregistered_scene_api")


def test_read_separates_q_v_and_world_keys_from_slots():
    model = selected_world_model()
    state = model.state()
    result = state.read(fields=["joint_q", "joint_qd"], worlds=[3])
    assert result.world_keys == (3,) and result.time == (0,) and result.stamps == ()
    np.testing.assert_array_equal(result.joint_q, [3, 4, 5])
    np.testing.assert_array_equal(result.joint_qd, [20, 30])
    # Caller selection order does not change the model's world packing order.
    result = state.read(fields=["joint_qd"], worlds=[3, 17])
    assert result.world_keys == (17, 3) and result.fields == ("joint_qd",)
    assert result.joint_q is None and result.drive_effort is None
    np.testing.assert_array_equal(result.joint_qd, [10, 20, 30])
    empty_world = state.read(fields=["joint_q", "joint_qd"], worlds=[99])
    assert empty_world.world_keys == (99,) and empty_world.joint_q.shape == (0,)
    assert empty_world.joint_qd.shape == (0,)


def test_read_slices_generalized_forces_in_v_order_and_keeps_stamps():
    state = selected_world_model().state()
    stamps = tuple(sim.CommitStamp("read-fixture", w, 2, i + 1, i + 1)
                   for i, w in enumerate(state.world_keys))
    # Fixture publications only: this test verifies field selection, not physics.
    state._frame = replace(state._frame, time=(.125, .25, .5), stamps=stamps,
                           drive_effort=np.array([100, 200, 300], dtype=float).tobytes(),
                           contact_effort=np.array([1, 2, 3], dtype=float).tobytes())
    result = state.read(fields=["drive_effort", "contact_effort"], worlds=[3, 99])
    assert result.world_keys == (99, 3) and result.time == (.25, .5)
    assert result.stamps == stamps[1:]
    np.testing.assert_array_equal(result.drive_effort, [200, 300])
    np.testing.assert_array_equal(result.contact_effort, [2, 3])
    assert result.joint_q is result.joint_qd is None


def test_read_is_immutable_owned_and_snapshot_keeps_legacy_copy_behavior():
    state = selected_world_model().state()
    before = state.read(fields=["joint_q"], worlds=[17])
    with pytest.raises(ValueError):
        before.joint_q[0] = 99
    with pytest.raises(ValueError):
        before.joint_q.flags.writeable = True
    before.joint_q.shape = (1, 2)
    before.joint_q.dtype = np.uint8
    fresh = state.read(fields=["joint_q"], worlds=[17])
    assert fresh.joint_q.shape == (2,) and fresh.joint_q.dtype == np.float64
    np.testing.assert_array_equal(fresh.joint_q, [1, 2])
    legacy = state.snapshot()
    legacy.joint_q[:] = -1
    np.testing.assert_array_equal(state.joint_q, [1, 2, 3, 4, 5])


@pytest.mark.parametrize("fields", [["body_q"], ["particle_q"], ["drive_effort"], ["contact_effort"], [7]])
def test_read_does_not_fabricate_missing_fields(fields):
    with pytest.raises(ValueError, match="E_FIELD_UNAVAILABLE"):
        selected_world_model().state().read(fields=fields)


@pytest.mark.parametrize("worlds", [[False], [True], [17.0], [0], [17, 17]])
def test_read_rejects_ambiguous_or_unknown_world_selection(worlds):
    with pytest.raises(ValueError):
        selected_world_model().state().read(fields=["joint_q"], worlds=worlds)


def test_read_allows_empty_selections_and_rejects_ambiguous_fields():
    state = selected_world_model().state()
    result = state.read(fields=["joint_q"], worlds=[])
    assert result.world_keys == result.time == result.stamps == ()
    assert result.joint_q.shape == (0,)
    assert state.read(fields=[]).fields == ()
    with pytest.raises(ValueError, match="duplicate"):
        state.read(fields=["joint_q", "joint_q"])
    with pytest.raises(TypeError):
        state.read(fields="joint_q")
    state._lease = True
    try:
        with pytest.raises(RuntimeError, match="in-flight"):
            state.read(fields=["joint_q"])
    finally:
        state._lease = False


def test_preserved_html_fragments_match_extracted_source_hashes():
    metadata = json.loads((FIXTURES / "source.json").read_text(encoding="utf-8"))
    for name, record in metadata["fragments"].items():
        text = (FIXTURES / name).read_bytes().replace(b"\r\n", b"\n")
        assert sha256(text).hexdigest() == record["sha256"]


@pytest.mark.parametrize("adapter", ["host_robot", "host_batch"])
def test_original_displayed_host_script_runs_1000_steps(adapter):
    spec = importlib.util.spec_from_file_location("h01_original_runner", FIXTURES / "run_original.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.run_original(adapter=adapter)
    assert result["source_variant"] == ("verbatim" if adapter == "host_robot" else "documented adapter switch")
    assert result["tick"] == 1000 and result["accepted"] == [True]
    assert result["time_s"] == pytest.approx(1.0)
    assert result["world_keys"] == [17] and result["fields"] == ["joint_q", "joint_qd"]
    np.testing.assert_allclose(result["joint_q"], [.017465404765889078, .027834475119036316],
                               rtol=0, atol=1e-13)


def test_documented_cube_equivalent_keeps_full_edge_and_density_semantics():
    from phymeo.sim._rigid import mass_properties

    builder = ph.ModelBuilder()
    shape = ph.Shape("box_collision", ph.Box((.2, .2, .2)))
    body = ph.RigidBody((shape,), ph.ShapeMass(125))
    box = builder.add_body(body, name="box", base_position=(0, 0, 1))
    model = builder.finalize(device="cpu")
    properties = mass_properties(model.instance(box).record.asset)
    assert properties.mass == pytest.approx(1)
    np.testing.assert_allclose(properties.inertia_com, np.eye(3) / 150, rtol=1e-14, atol=0)
    np.testing.assert_array_equal(model.state().joint_q, [0, 0, 1, 0, 0, 0, 1])
