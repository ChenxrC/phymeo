"""Generate the H1 regression oracle with the native MuJoCo 4.1.0 Python binding."""

import hashlib
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np


def reference(path):
    assert mj.__version__ == "4.1.0"
    model = mj.MjModel.from_xml_path(str(path))
    model.opt.timestep = .001
    data = mj.MjData(model)
    motors = []
    for i in range(model.nu):
        joint = int(model.actuator_trnid[i, 0])
        assert model.actuator_trntype[i] == mj.mjtTrn.mjTRN_JOINT
        assert model.actuator_ctrllimited[i] and not model.actuator_forcelimited[i]
        assert model.jnt_limited[joint]
        motors.append(dict(motor=model.actuator(i).name, joint=model.joint(joint).name,
                           ctrl=i, q=int(model.jnt_qposadr[joint]), v=int(model.jnt_dofadr[joint]),
                           gear=float(model.actuator_gear[i, 0]), bounds=model.actuator_ctrlrange[i].tolist(),
                           joint_range=model.jnt_range[joint].tolist()))
    frames = []
    knee = model.actuator("left_knee_joint").id
    for command in (2., 320., -320.):
        data.ctrl[knee] = command
        mj.mj_step(model, data)
        force = data.qfrc_actuator.copy()
        motor_force = float(data.actuator_force[knee])
        mj.mj_forward(model, data)
        body = data.body("left_ankle_link")
        frames.append(dict(command=command, time=data.time, motor_force=motor_force,
                           actuator_torque=force.tolist(), q=np.r_[data.qpos[:3], data.qpos[4:7],
                           data.qpos[3], data.qpos[7:]].tolist(), v=data.qvel.tolist(),
                           ankle_xyz=body.xpos.tolist(), ankle_rotation=body.xmat.reshape(3, 3).tolist()))
    return dict(mujoco=mj.__version__, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                timestep=model.opt.timestep, motors=motors, frames=frames)


if __name__ == "__main__":
    result = reference(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
