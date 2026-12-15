"""Reproject native rigid instance and depth passes without a rendering device."""

import numpy as np

from .adapters.cycles_passes import rigid_screen_motion as _project_hits
from .cameras import Camera, validate_exposure
from .scene import SceneFrame, VisualScene, _unit_rotation, validate_scene_frame


def _rotation(pose):
    x, y, z, w = _unit_rotation(pose)
    cross = np.array(((0., -z, y), (z, 0., -x), (-y, x, 0.)))
    return np.eye(3) + 2 * (w * cross + cross @ cross)


def _snapshot(scene, frame, camera):
    # Work in each camera's local frame. The projection helper expects
    # homogeneous NDC with clip.w = -z and a top-down viewport.
    w, h = camera.width, camera.height
    n, f = camera.near_m, camera.far_m
    clip = np.array(((2*camera.fx_px/w, 0., 1 - 2*camera.cx_px/w, 0.),
                     (0., 2*camera.fy_px/h, 2*camera.cy_px/h - 1, 0.),
                     (0., 0., -(f+n)/(f-n), -2*n*f/(f-n)),
                     (0., 0., -1., 0.)))
    rotation = _rotation(camera.world_pose).T
    origin = np.asarray(camera.world_pose.position_m, np.float64)
    nodes = {}
    for node in frame.nodes:
        pose = node.world_pose
        matrix = np.eye(4)
        matrix[:3, :3] = rotation @ _rotation(pose)
        matrix[:3, 3] = rotation @ (pose.position_m - origin)
        nodes[node.node_id] = matrix
    # Each static Instance.local_pose cancels in previous @ inverse(current).
    world = {str(item.id): nodes[item.node_id] for item in scene.instances}
    return dict(size=(w, h), world_to_clip=clip, world=world)


def rigid_screen_motion(scene: VisualScene, frame: SceneFrame, camera: Camera,
                        previous_frame: SceneFrame, previous_camera: Camera,
                        instance_id, forward_depth):
    """Return (motion, projected_depth) from the current capture to the previous.

    Use matching HxW native instance IDs and positive forward depths in metres.
    Supply the actual pinhole cameras used to capture the guides, including
    their principal point jitter. The float32 HxWx2 offsets are positive right
    and down. Adding them to the current pixel center locates the same surface
    in the previous exposure. The float32 HxW result predicts its forward depth
    there. Background, unknown IDs and invalid or clipped depths give NaNs.

    Offscreen coordinates remain unclamped. The history consumer must reject
    them and check visibility against its own depth and instance IDs. Only
    rigid motion is represented, not secondary reflection or deformation.
    """
    for exposure, lens in ((frame, camera), (previous_frame, previous_camera)):
        validate_scene_frame(scene, exposure)
        validate_exposure(exposure, lens)
    if (frame.key.world_id, frame.key.epoch) != (previous_frame.key.world_id, previous_frame.key.epoch):
        raise ValueError('motion requires frames from the same world and epoch')
    h, w = camera.height, camera.width
    if (previous_camera.height, previous_camera.width) != (h, w):
        raise ValueError('sensor dimensions must agree')
    ids = np.asarray(instance_id)
    depth = np.asarray(forward_depth)
    if ids.shape != (h, w) or ids.dtype.kind not in 'iu' or (ids < 0).any() or (ids > 2**32-1).any():
        raise ValueError('instance_id must be an HxW array of uint32-range integers')
    if depth.shape != (h, w) or depth.dtype.kind not in 'fiu':
        raise ValueError('forward_depth must be a real HxW array')

    current = _snapshot(scene, frame, camera)
    previous = _snapshot(scene, previous_frame, previous_camera)
    flow = np.empty((h, w, 2), np.float32)
    predicted = np.empty((h, w), np.float32)
    x = (np.arange(w) + .5 - camera.cx_px) / camera.fx_px
    y = (camera.cy_px - np.arange(h) - .5) / camera.fy_px
    # Bound the temporary position, projection and object-grouping arrays.
    rows = max(1, 262144 // w)
    for top in range(0, h, rows):
        bottom = min(top + rows, h)
        sl = slice(top, bottom)
        z = depth[sl]
        valid = (ids[sl] > 0) & np.isfinite(z) & (z >= camera.near_m) & (z <= camera.far_m)
        z = np.where(valid, z, 0.).astype(np.float32)
        points = np.stack((x[None, :] * z, y[sl, None] * z, -z), axis=2).astype(np.float32)
        crop = (0, top, w, bottom)
        flow[sl], predicted[sl] = _project_hits(
            points, np.where(valid, ids[sl], 0), dict(current, top_down_crop_xyxy=crop),
            dict(previous, top_down_crop_xyxy=crop), return_depth=True)
    invalid = ((predicted < previous_camera.near_m) | (predicted > previous_camera.far_m)
               | ~np.isfinite(flow).all(axis=2))
    flow[invalid] = np.nan
    predicted[invalid] = np.nan
    return flow, predicted
