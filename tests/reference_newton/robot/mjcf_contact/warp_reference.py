"""Run with the official mujoco, mujoco-warp and warp-lang wheels in isolation."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp


def sample(path, device):
    source = mujoco.MjModel.from_xml_path(str(path))
    with wp.ScopedDevice(device):
        model = mjw.put_model(source)
        data = mjw.make_data(source, nworld=1, nconmax=16, njmax=64)
        assert data.qvel.dtype == wp.float32
        model.opt.graph_conditional = False
        mjw.step(model, data)
        wp.synchronize_device(device)
        n = int(data.nacon.numpy().item())
        ids = wp.array(np.arange(n, dtype=np.int32), dtype=wp.int32)
        loads = wp.zeros(n, dtype=wp.spatial_vector)
        mjw.contact_force(model, data, ids, True, loads)
        f = loads.numpy()
        contacts = {}
        for i, (a, b) in enumerate(data.contact.geom.numpy()[:n]):
            geom1, geom2 = source.geom(int(a)).name, source.geom(int(b)).name
            assert geom2.endswith("_ball") and geom2 not in contacts
            contacts[geom2] = dict(surface=geom1, position=data.contact.pos.numpy()[i].tolist(),
                                   distance=float(data.contact.dist.numpy()[i]), force=f[i, :3].tolist())
        return dict(xml_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    qvel=data.qvel.numpy()[0].tolist(), q_constraint=data.qfrc_constraint.numpy()[0].tolist(),
                    inverse_weight=source.body_invweight0[1:, 0].tolist(), contacts=contacts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("device", choices=("cpu", "cuda:0"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    result = dict(mujoco=mujoco.__version__, mujoco_warp=mjw.__version__, warp=wp.__version__, device=args.device)
    result["cases"] = {name: sample(root / f"{name}.xml", args.device) for name in ("pair", "terrain")}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
