"""Installed HOST example: two real fixed-base arms share one physical box.

Run ``python -I -m phymeo.sim.coupled_host`` outside the source tree. The small
URDFs are self-authored temporary inputs; no repository fixture or GPU is used.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..constraints.robot_contact import RobotContactMaterial
from ._builder import ModelBuilder
from ._coupled_data import observation_fingerprint
from ._coupled_robot import CoupledRobotSolver
from ._rigid import Box, RigidBody, Shape, ShapeMass


def _urdf(center):
    return f'''<robot name="public_coupled_slider">
<link name="base"/><link name="tool">
<inertial><mass value="2"/><inertia ixx="0.01" iyy="0.01" izz="0.01"
ixy="0" ixz="0" iyz="0"/></inertial>
<collision name="sphere"><geometry><sphere radius="0.0625"/></geometry></collision>
</link><joint name="slide" type="prismatic"><parent link="base"/><child link="tool"/>
<origin xyz="{center} 0 0.25"/><axis xyz="1 0 0"/>
<limit lower="-0.1" upper="0.1" effort="20" velocity="1"/>
</joint></robot>'''


def build_example_model(*, kp=0., kd=0.):
    """Build the two sliders and their common free box for stepping or live observation."""
    builder = ModelBuilder(world_key=17, gravity=(0., 0., 0.))
    with TemporaryDirectory(prefix="phymeo-coupled-host-") as directory:
        handles = []
        for name, x in (("left", -.124), ("right", .124)):
            path = Path(directory) / f"{name}.urdf"
            path.write_text(_urdf(x), encoding="utf-8")
            handle = builder.add_urdf(path, name=name)
            builder.set_drive(handle, kp=kp, kd=kd, effort_limit=20.)
            handles.append(handle)
        box = builder.add_body(RigidBody((Shape("box", Box((.125, .125, .125))),), ShapeMass(512.)),
                               name="box", base_position=(0., 0., .25))
        builder.add_coupled_pair(*handles, excluded=True)
        for handle in handles:
            builder.add_coupled_pair(handle, box, material=RobotContactMaterial(2000., 0., 0.))
        return builder.finalize(), handles, box


def run_example():
    model, handles, _ = build_example_model()
    # Source files are gone: construction and replay consume only frozen imported data.
    with CoupledRobotSolver(model) as solver:
        a, out, control = model.state(), model.state(), model.control()
        for handle in handles:
            control.set_joint_targets(handle, feedforward=[0.])
        accepted = []
        for _ in range(5):
            receipt = solver.step(a, out, control, .001)
            if receipt.accepted != (True,):
                raise RuntimeError(f"normal coupled step failed: {receipt.reason}")
            observed = solver.observe()
            if observed.native.step_number != out.stamps[0].tick:
                raise RuntimeError("joint and native observations have different committed frames")
            accepted.append({"tick": out.stamps[0].tick, "time_s": out.time[0],
                             "q": out.joint_q.tolist(), "v": out.joint_qd.tolist(),
                             "contact_effort": out.contact_effort.tolist(),
                             "active_contacts": len(observed.native.loads.contacts)})
            a, out = out, a
        before = solver.observe()
        control.set_joint_targets(handles[0], feedforward=[20.])
        rejected = solver.step(a, out, control, 2.)
        after = solver.observe()
        unchanged = observation_fingerprint(before) == observation_fingerprint(after)
        if rejected.accepted != (False,) or rejected.reset_required != (False,) or not unchanged:
            raise RuntimeError("expected bounded joint rejection without a new physical publication")
        a = solver.reset()
        control.set_joint_targets(handles[0], feedforward=[0.])
        recovered = solver.step(a, model.state(), control, .001)
        if recovered.accepted != (True,):
            raise RuntimeError(f"reset did not recover the real coupled owner: {recovered.reason}")
        final = solver.observe()
        return {"schema": "phymeo-sim-coupled-host-v1", "backend": "host_multi_robot",
                "world_key": 17, "precision": "float64", "qvd": [model.nq, model.nv, model.nd],
                "source_sha256": [r.record.source_sha256 for r in model.instances],
                "accepted": accepted, "rejected_reason": rejected.reason,
                "rejected_status": rejected.status.value,
                "rejected_reset_required": list(rejected.reset_required),
                "rejected_frame_unchanged": unchanged, "reset_generation": final.frame.stamps[0].generation,
                "recovered_tick": final.frame.stamps[0].tick,
                "recovered_time_s": final.frame.time[0]}


def main():
    print(json.dumps(run_example(), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
