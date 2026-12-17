"""Generate independent reset/step/reset references with MuJoCo C 4.1.0."""
import hashlib
import json
from pathlib import Path

import mujoco


def sample(model, data):
    mujoco.mj_forward(model, data)
    fields = {name: getattr(data, name).tolist() for name in
              ("qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat")}
    return dict(time=data.time, **fields, target_xyz=data.body("target").xpos.tolist(),
                target_quat=data.body("target").xquat.tolist())


def reference(path):
    assert mujoco.__version__ == "4.1.0"
    model = mujoco.MjModel.from_xml_path(str(path))
    result = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "mujoco": mujoco.__version__}
    for name in ("default", "running", "prefix"):
        data = mujoco.MjData(model)
        frames = []
        for i in range(4):
            if i % 2 == 0:
                if name == "default":
                    mujoco.mj_resetData(model, data)
                else:
                    mujoco.mj_resetDataKeyframe(model, data, model.key(name).id)
            else:
                mujoco.mj_step(model, data)
            force = data.qfrc_actuator.copy() if i % 2 else None
            frame = sample(model, data)
            frame["solve_torque"] = (data.qfrc_actuator if force is None else force).tolist()
            frames.append(frame)
        result[name] = frames
    return result


if __name__ == "__main__":
    path = Path(__file__).with_name("keyframe_inputs.xml")
    path.with_suffix(".json").write_text(json.dumps(reference(path), indent=2, allow_nan=False) + "\n", encoding="utf-8")
