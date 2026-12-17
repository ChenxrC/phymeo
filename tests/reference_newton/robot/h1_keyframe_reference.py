"""Generate default and home H1 states with native MuJoCo C 4.1.0."""
import hashlib
import json
import sys
from pathlib import Path

import mujoco
import numpy as np


def sample(model, data):
    mujoco.mj_forward(model, data)
    return dict(time=data.time, q=np.r_[data.qpos[:3], data.qpos[4:7], data.qpos[3], data.qpos[7:]].tolist(),
                v=data.qvel.tolist(), poses={name: {"xyz": data.body(name).xpos.tolist(),
                "rotation": data.body(name).xmat.reshape(3, 3).tolist()} for name in
                ("pelvis", "left_ankle_link", "right_ankle_link")})


def reference(path):
    assert mujoco.__version__ == "4.1.0"
    model = mujoco.MjModel.from_xml_path(str(path))
    model.opt.timestep = .001
    result = {"mujoco": mujoco.__version__, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    for start in ("default", "home"):
        data = mujoco.MjData(model)
        if start == "home":
            mujoco.mj_resetDataKeyframe(model, data, model.key(start).id)
        else:
            mujoco.mj_resetData(model, data)
        frames = [sample(model, data)]
        mujoco.mj_step(model, data)
        frames.append(sample(model, data))
        result[start] = frames
    return result


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(reference(Path(sys.argv[1])), indent=2, allow_nan=False) + "\n",
                                 encoding="utf-8")
