"""Optional independent verification of both frozen FANUC collision inputs."""

from xml.etree import ElementTree as ET

import numpy as np


def warp_oracle(m, ref, capture):
    """Recompute contacts without using any PHYMEO collision result."""
    import mujoco
    import mujoco_warp as mjw
    import warp as wp
    from phycore_cases import robot_path

    data = mujoco.MjData(m)
    data.qpos[:] = ref["qpos"]
    mujoco.mj_forward(m, data)
    model = mjw.put_model(m)
    device = mjw.put_data(m, data, nworld=1, nconmax=128, njmax=256)
    if capture is not None:
        # Rebuild the authored (uncentered) support maps directly from the binary STLs.
        path = robot_path("fanuc")
        vertices, boxes = [], []
        for node in ET.parse(path).findall(".//collision/geometry/mesh"):
            triangles = np.fromfile(path.parent / node.attrib["filename"], offset=84,
                                    dtype=[("normal", "<3f"), ("points", "<9f"), ("attr", "<u2")])
            points = np.unique(triangles["points"].reshape(-1, 3), axis=0)
            vertices.append(points)
            lo, hi = points.min(axis=0), points.max(axis=0)
            boxes.append([(hi + lo) / 2, (hi - lo) / 2])
        np.testing.assert_array_equal(list(map(len, vertices)), m.mesh_vertnum)
        model.mesh_graphadr.fill_(-1)
        model.mesh_vert.assign(np.concatenate(vertices))
        model.geom_aabb.assign(np.asarray(boxes).reshape(model.geom_aabb.numpy().shape))
        radii = np.asarray([np.linalg.norm(v, axis=1).max() for v in vertices])
        model.geom_rbound.assign(radii.reshape(model.geom_rbound.numpy().shape))
        for field, source in (("geom_xpos", data.xpos[1:]), ("geom_xmat", data.xmat[1:])):
            target = getattr(device, field)
            value = np.asarray(capture[field], dtype=np.float32).reshape(target.numpy().shape)
            np.testing.assert_allclose(value.reshape(source.shape), source, atol=1e-6, rtol=0)
            target.assign(value)
    mjw.collision(model, device)
    wp.synchronize()
    count = int(device.nacon.numpy()[0])
    pairs = list(map(tuple, device.contact.geom.numpy()[:count]))
    assert len(pairs) == len(ref["fields"]["geom"])
    order = [pairs.index(tuple(pair)) for pair in ref["fields"]["geom"]]
    return {k: getattr(device.contact, k).numpy()[order] for k in ("dist", "pos", "frame")}
