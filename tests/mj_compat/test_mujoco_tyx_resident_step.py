"""Resident dynamics retains the eager public receipt and transaction contracts."""

from contextlib import ExitStack

import numpy as np
import pytest

import mj_compat.test_mujoco_tyx_activation as fixture
from phymeo.backends.mujoco_runtime import MuJoCoInitialState
from phymeo.training.resident_stepper import PhysicsStepFailure

pytestmark = pytest.mark.tyx


@pytest.mark.parametrize("mode", fixture.MODES)
@pytest.mark.parametrize("case", ("hinge", "coupled"))
def test_lazy_receipts_bind_accepted_controls_and_selected_worlds(mode, case, monkeypatch):
    keys = (71, 4, 19)
    with ExitStack() as stack:
        runtimes = []
        for _ in range(2):
            _, model, _, _, runtime = fixture.fixture(fixture.source(case), mode, keys)
            runtimes.append(stack.enter_context(runtime))
        resident, eager = runtimes
        assert resident.supports_resident_step

        def set_commands(t):
            commands = {k: fixture.control(model, t, slot=i) for i, k in enumerate(keys)}
            for engine in runtimes:
                engine.set_controls(commands)

        def no_details(*args):
            raise AssertionError("full diagnostic read or Python receipt during resident step")

        for tick in (0, 1, 7, 10):
            set_commands(tick)
            with monkeypatch.context() as patch:
                patch.setattr(resident._device, "download", no_details)
                patch.setattr(resident._device, "download_accepted", no_details)
                patch.setattr(resident, "_step_publications", no_details)
                assert resident.step_resident(0.001) == eager.step(0.001)
        set_commands(25)
        assert fixture.encode(resident.snapshot([4])) == fixture.encode(eager.snapshot([4]))
        assert resident._resident_step.materialized == {4}

        accepted = eager.checkpoint().to_bytes()
        revision = resident.checkpoint_revision
        with monkeypatch.context() as patch:

            def reject(draft):
                raise ValueError("late publication rejection")

            patch.setattr(resident, "_validate_step_draft_locked", reject)
            for _ in range(2):
                with pytest.raises(ValueError, match="late publication rejection"):
                    resident.step_resident(0.001)
                assert resident.checkpoint_revision == revision

        assert resident.checkpoint().to_bytes() == accepted
        assert fixture.encode(resident.snapshot()) == fixture.encode(eager.snapshot())
        assert resident.step_resident(0.001) == eager.step(0.001)
        assert resident.step(0.001) == eager.step(0.001)
        assert resident.checkpoint().to_bytes() == eager.checkpoint().to_bytes()

        set_commands(3)
        assert resident.step_resident(0.001) == eager.step(0.001)
        with resident.clone([19, 4]) as ca, eager.clone([19, 4]) as cb:
            assert ca.checkpoint().to_bytes() == cb.checkpoint().to_bytes()
        point = eager.checkpoint()
        for runtime in runtimes:
            runtime.reset_states(
                {4: MuJoCoInitialState(q=[0.0] * model.nq)},
                expected_revision=runtime.checkpoint_revision,
            )
        assert resident.checkpoint().to_bytes() == eager.checkpoint().to_bytes()
        assert resident.step_resident(0.001) == eager.step(0.001)
        for runtime in runtimes:
            runtime.restore(point, expected_revision=runtime.checkpoint_revision)
        assert resident.checkpoint().to_bytes() == eager.checkpoint().to_bytes()


@pytest.mark.parametrize("mode", fixture.MODES)
def test_rejected_resident_candidate_keeps_last_accepted_physics(mode, monkeypatch):
    keys = (4, 11)
    with ExitStack() as stack:
        runtimes = []
        for _ in range(2):
            _, model, _, _, runtime = fixture.fixture(fixture.source("hinge"), mode, keys)
            runtime = stack.enter_context(runtime)
            runtime.set_controls({k: fixture.control(model, 5) for k in keys})
            runtimes.append(runtime)
        resident, eager = runtimes
        resident.step_resident(0.001)
        eager.step(0.001)
        current = resident.checkpoint_revision
        original = resident._device.advance

        def corrupt(*args):
            original(*args)
            device = resident._device
            with device.runtime_scope():
                mass = device._get(device.mass)
                mass[-1, 0, 0] = np.nan
                device._put(device.mass, mass)

        with monkeypatch.context() as patch:
            patch.setattr(resident._device, "advance", corrupt)
            with pytest.raises(PhysicsStepFailure) as error:
                resident.step_resident(0.001)
            assert error.value.accepted_worlds == dict.fromkeys(keys, False)
            assert resident.checkpoint_revision == current
        assert resident.checkpoint().to_bytes() == eager.checkpoint().to_bytes()
        assert resident.step_resident(0.001) == eager.step(0.001)
        assert resident.checkpoint().to_bytes() == eager.checkpoint().to_bytes()


@pytest.mark.parametrize(
    ("mode", "use_legacy_readback"),
    (
        ("interpret", False),
        pytest.param("cuda", False, marks=pytest.mark.cuda),
        pytest.param("cuda", True, marks=pytest.mark.cuda),
    ),
    ids=("interpret", "cuda", "cuda-legacy-readback"),
)
def test_selected_diagnostics_transfer_only_unobserved_world_rows(
    mode, use_legacy_readback, monkeypatch
):
    if use_legacy_readback:
        tx = pytest.importorskip("tyx")
        monkeypatch.delattr(tx.CudaArray, "copy_to_host", raising=False)
    keys = (61, 14, 99, 4)
    with ExitStack() as stack:
        engines = []
        for _ in range(2):
            _, model, _, _, runtime = fixture.fixture(fixture.source("hinge"), mode, keys)
            engines.append(stack.enter_context(runtime))
            runtime.set_controls(
                {k: fixture.control(model, 12, slot=i) for i, k in enumerate(keys)}
            )
            runtime.step_resident(0.001)
        partial, complete = engines
        before = complete.counters["downloaded_bytes"]
        reference = complete.integration_snapshot()
        all_bytes = complete.counters["downloaded_bytes"] - before
        if mode == "cuda":
            assert all_bytes > 0
        calls = []
        original = partial._device.download_accepted

        def inspect_rows(rows):
            calls.append(rows)
            result = original(rows)
            assert all(v.shape[0] == len(rows) for v in result.values())
            return result

        monkeypatch.setattr(partial._device, "download_accepted", inspect_rows)
        before = partial.counters["downloaded_bytes"]
        rows = (99, 61)
        actual = partial.integration_snapshot(rows)
        assert tuple(actual) == rows
        assert fixture.encode(actual) == fixture.encode({k: reference[k] for k in rows})
        assert partial.counters["downloaded_bytes"] - before == all_bytes // 2
        before = partial.counters["downloaded_bytes"]
        partial.integration_snapshot([61, 99])
        assert partial.counters["downloaded_bytes"] == before
        partial.snapshot([4, 99])
        assert partial.counters["downloaded_bytes"] - before == all_bytes // 4
        assert calls == [(0, 2), (3,)]


@pytest.mark.parametrize("mode", fixture.MODES)
def test_resident_entry_uses_existing_eager_route_for_real_contacts(mode):
    import mj_compat.test_mujoco_tyx_normal_contacts as normal
    from phymeo.backends.mujoco_runtime import MuJoCoRuntime
    from phymeo.builders.mujoco_compiler import compile_mujoco_xml

    compiled = compile_mujoco_xml(normal._slider_pair(), require_asset=False)
    with ExitStack() as stack:
        engines = [
            stack.enter_context(
                MuJoCoRuntime(compiled, mode=mode, implementation="tyx", world_keys=(41, 7))
            )
            for _ in range(2)
        ]
        fallback, eager = engines
        assert not fallback.supports_resident_step
        assert fallback.step_resident(0.001) == eager.step(0.001)
        assert fallback._resident_step is None
        assert all(len(s.last_step.contacts) == 2 for s in fallback.integration_snapshot().values())
        assert fallback.checkpoint().to_bytes() == eager.checkpoint().to_bytes()
