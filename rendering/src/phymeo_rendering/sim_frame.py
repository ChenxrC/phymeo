"""Convert one committed Phymeo model frame to the existing viewer scene contract."""

from .scene import FrameKey, NodePose, Pose, SceneFrame, validate_scene_frame


def scene_frame_from_sim(scene, model, frame, node_links):
    """Map visual node IDs to authored link handles, using the physical world's frame clock."""
    from phymeo.sim import link_pose

    if frame.model_id != model.model_id or len(frame.stamps) != 1:
        raise ValueError("the viewer bridge requires a confirmed single-world frame of this model")
    stamp = frame.stamps[0]
    key = FrameKey(scene.key, f"{stamp.runtime_id}/{stamp.world_key}", stamp.generation,
                   stamp.epoch, stamp.tick, "authored" if stamp.tick == 0 else "accepted_endpoint")
    nodes = tuple(NodePose(name, Pose(*link_pose(model, frame, link)))
                  for name, link in node_links.items())
    result = SceneFrame(key, frame.time[0], nodes)
    validate_scene_frame(scene, result)
    return result
