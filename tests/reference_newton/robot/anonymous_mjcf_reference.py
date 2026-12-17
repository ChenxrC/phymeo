"""Generate 1 ms default-state references using MuJoCo C 4.1.0 and the original MJCFs."""
import hashlib
import json
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parents[3] / "src/mujoco_tyx/test_data"
ASSETS = ("actuation/muscle.xml", "actuation/site.xml", "collision.xml",
          "tendon/armature.xml", "tendon/damping.xml", "tendon/fixed.xml")


def reference(path):
    model = mujoco.MjModel.from_xml_path(str(path))
    model.opt.timestep = .001
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), q=data.qpos.tolist(),
                v=data.qvel.tolist(), xyz=data.xpos[1:].tolist(), rotation=data.xmat[1:].reshape(-1, 3, 3).tolist())


if __name__ == "__main__":
    assert mujoco.__version__ == "4.1.0"
    rows = {name: reference(ROOT / name) for name in ASSETS}
    Path(__file__).with_name("anonymous_mjcf_reference.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf8")
