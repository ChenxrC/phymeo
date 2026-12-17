"""Online PhyCore candidate endpoints and implicit MPM share a publication boundary."""

import os
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from phymeo import PhyCoreInputError, sim

ARM = Path(__file__).resolve().parents[1] / "reference_newton/robot/arm.mjcf.xml"


@pytest.fixture
def pair():
    if not os.environ.get("PHYMEO_PHYCORE_SOURCES") or not pytest.importorskip("tyx").cuda.is_available():
        pytest.skip("requires a native CUDA payload")
    arm = sim.ModelBuilder(gravity=(0, 0, -9.81))
    arm.add_mjcf(ARM, name="arm")
    arm.configure_multibody(timestep=.005)
    sand = sim.ModelBuilder(gravity=(0, 0, -9.81))
    for i, j, k in product(range(2), repeat=3):
        sand.add_particle((.04*i, .04*j, .5+.04*k), inverse_mass=1., radius=.02, mpm_material={})
    with sim.solvers.SolverPhyCore(arm.finalize(device="cuda:0"),
                                   execution_options={"body_observations": True}) as rigid:
        yield rigid, sand.finalize(device="cuda:0")


@pytest.mark.cuda
def test_coupled_endpoints_reset_and_recovery(pair, monkeypatch):
    rigid, sand = pair
    batch = rigid.batch_execution()
    for interval in [0, -1, 1.5, True]:
        with pytest.raises(ValueError, match="positive integer"):
            sim.RigidMPMCoupling(rigid, sand, collider_bodies=["arm::tool"], rigid_steps_per_mpm=interval)
    for names in [[], ["missing"], ["arm::tool", "arm::tool"]]:
        with pytest.raises(ValueError, match="collider"):
            sim.RigidMPMCoupling(rigid, sand, collider_bodies=names)
    with sim.RigidMPMCoupling(rigid, sand, collider_bodies=["arm::tool"], rigid_steps_per_mpm=4,
                              mpm_options={"voxel_size": .1}) as coupled:
        assert coupled.collider_count == 1
        with pytest.raises(RuntimeError, match="already has a coupling"):
            sim.RigidMPMCoupling(rigid, sand, collider_bodies=["arm::tool"])
        with pytest.raises(RuntimeError, match="close the coupling"):
            rigid.close()

        def positions():
            return coupled.read_particle_field("particle_position")

        def check(tick):
            assert coupled.progress == dict(rigid_steps=tick, particle_sample_step=tick//4*4,
                                            particle_frames=tick//4)

        initial = positions()

        def reject_input(ticket):
            raise PhyCoreInputError("invalid drive")

        with monkeypatch.context() as patch:
            patch.setattr(batch, "complete_execution", reject_input)
            with pytest.raises(PhyCoreInputError, match="invalid drive"):
                coupled.step(4)
        check(0)
        assert not batch.has_pending
        np.testing.assert_array_equal(positions(), initial)
        coupled.step(4)
        first = positions()
        assert (first[:, 2] < initial[:, 2]).all()
        coupled.step(4)
        second = positions()
        for grouping in [(2, 2, 2, 2), (1,)*8, (3, 4, 1), (5, 0, 3), (8,)]:
            coupled.reset()
            tick = 0
            check(tick)
            for count in grouping:
                coupled.step(count)
                tick += count
                check(tick)
                np.testing.assert_array_equal(positions(), [initial, first, second][tick//4])
                if tick % 4 == 0:
                    # Native quaternion is wxyz. A Z-up surface uses xyzw.
                    pose = coupled._boundary._poses.numpy()
                    idx = coupled._boundary._indices.numpy()[0]
                    store = batch.storage_binding()
                    q = store.borrow("body_rotation_wxyz", batch.active_bank).numpy().reshape(-1, 4)[idx]
                    np.testing.assert_array_equal(pose[3:], q[[1, 2, 3, 0]])

        for name in ["complete_execution", "step_resident"]:
            owner = batch if name == "complete_execution" else coupled._particles
            accepted = batch.active_bank
            original = getattr(owner, name)

            def fail(*args, **kwargs):
                original(*args, **kwargs)
                raise RuntimeError("injected")

            with monkeypatch.context() as patch:
                patch.setattr(owner, name, fail)
                with pytest.raises(RuntimeError, match="injected"):
                    coupled.step(4)
            assert batch.active_bank == accepted and not batch.has_pending
            for operation in [positions, coupled.step, lambda: coupled.progress]:
                with pytest.raises(RuntimeError, match="reset"):
                    operation()
            coupled.reset()
            check(0)
            np.testing.assert_array_equal(positions(), initial)
            coupled.step(4)
            np.testing.assert_array_equal(positions(), first)

        coupled.reset()
        complete = batch.complete_execution

        def reject_second(ticket):
            if coupled.progress["rigid_steps"] == 4:
                reject_input(ticket)
            complete(ticket)

        with monkeypatch.context() as patch:
            patch.setattr(batch, "complete_execution", reject_second)
            with pytest.raises(RuntimeError, match="partial execution"):
                coupled.step(8)
        with pytest.raises(RuntimeError, match="reset"):
            positions()
        coupled.reset()
        check(0)

    with sim.RigidMPMCoupling(rigid, sand, collider_bodies=["arm::tool"],
                              mpm_options={"voxel_size": .1}) as rebound:
        rebound.step(2)
        assert rebound.progress == dict(rigid_steps=2, particle_sample_step=2, particle_frames=1)


@pytest.mark.cuda
def test_invalid_coupling_does_not_claim_sync_solver(pair):
    rigid, sand = pair
    with pytest.raises(ValueError, match="collider"):
        sim.RigidMPMCoupling(rigid, sand, collider_bodies=["unknown"])
    assert rigid.reset() is not None
