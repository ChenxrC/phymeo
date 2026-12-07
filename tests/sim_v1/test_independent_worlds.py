from pathlib import Path

import pytest

from phymeo import sim
from phymeo.sim import arm_host


def robot(world):
    b = sim.ModelBuilder(world_key=world)
    arm = b.add_urdf(Path(arm_host.__file__).with_name("arm.urdf"))
    b.set_drive(arm, kp=10, kd=1, effort_limit=[12, 8])
    return b.finalize(), arm


@pytest.mark.parametrize("workers", [1, 3])
def test_recovery_only_retries_world_that_failed_and_keeps_other_two_frames(workers):
    models, handles = zip(*(robot(i) for i in (17, 18, 19)))
    with sim.IndependentWorlds(models, workers=workers) as group:
        for key, handle in zip(group.worlds, handles):
            group.controls[key].set_joint_targets(handle, feedforward=[0.1, 0.2])
        for _ in range(10):
            group.step(dt=0.001)
        group.controls[18].set_joint_targets(handles[1], feedforward=[0.1, 8])
        first = group.step(dt=0.1)
        assert list(group.last_attempted.values()) == [True, True, True]
        assert [group.observe(k).stamps[0].tick for k in group.worlds] == [11, 10, 11]
        assert [r.status for r in first.values()] == [
            sim.StepStatus.ACCEPTED, sim.StepStatus.REJECTED, sim.StepStatus.ACCEPTED]
        group.controls[18].set_joint_targets(handles[1], feedforward=[0.1, 0.2])
        with pytest.raises(ValueError, match="outstanding"):
            group.step(dt=0.001)
        second = group.step(dt=0.1)
        assert list(group.last_attempted.values()) == [False, True, False]
        assert first[17] is second[17] and first[19] is second[19]
        assert all(r.accepted == (True,) for r in second.values())
        assert [group.observe(k).stamps[0].tick for k in group.worlds] == [11, 11, 11]
        group.reset()
        assert not any(group.last_attempted.values())
        assert all(group.observe(k).stamps[0].tick == 0 for k in group.worlds)
