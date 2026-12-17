"""Bind per-asset MJCF integration inputs to the compiled scene's native slots."""

from dataclasses import dataclass, replace
from xml.etree import ElementTree as ET

import numpy as np

from ..dynamics.rotation import quaternion_matrix
from ._phycore_mjcf import _pose


@dataclass(frozen=True)
class KeyframeReset:
    time: float
    ctrl: tuple[tuple[int, float], ...]
    act: tuple[tuple[int, float], ...]
    mocap: tuple[tuple[int, tuple, tuple], ...]


def _mocap_rows(root, asset, fields, mocap_slots):
    rows = []
    mp = fields.get("mpos", ())
    mq = fields.get("mquat", ())
    base = np.asarray(asset.orientation_xyzw)
    rotation = quaternion_matrix(base[None])[0]
    for i, body in enumerate(root.findall("worldbody//body[@mocap='true']")):
        name = body.attrib["name"]
        pos, quat = _pose(body, name)
        pos = np.array(pos)
        quat = np.roll(quat, 1)
        xyz, wxyz = mp[i*3:i*3+3], mq[i*4:i*4+4]
        # MuJoCo consumes complete mocap vectors. A trailing partial body uses its authored pose.
        if len(xyz) == 3:
            pos[:] = xyz
        if len(wxyz) == 4:
            quat[:] = wxyz
        norm = np.hypot.reduce(quat)
        if norm == 0:
            raise ValueError(f"{asset.name}::{name}: selected keyframe mquat must define an orientation")
        w, x, y, z = quat / norm
        vec = np.array((x, y, z))
        placed = (base[3]*w - base[:3] @ vec, *(base[3]*vec + w*base[:3] + np.cross(base[:3], vec)))
        rows.append((mocap_slots[f"{asset.name}::{name}"], tuple(asset.position + rotation @ pos), placed))
    return rows


def bind_keyframe_reset(template, assets):
    selected = [asset for asset in assets if asset.keyframe_fields]
    if not selected:
        return template
    compiled = template.compilation
    slots = {}
    act_address = 0
    for i, row in enumerate(compiled.imported_actuators, compiled.imported_actuator_offset):
        width = row.general.activation_count if row.general is not None else 0
        slots[row.name] = (i, act_address, width)
        act_address += width
    body_names = {index: name for name, index in template.body_bindings}
    mocap_slots = {body_names[body]: i for i, body in enumerate(getattr(compiled, "mocap_ids", ()))}
    clocks, ctrl, act, mocap = set(), [], [], []
    fp32_max = float(np.finfo(np.float32).max)
    for asset in selected:
        fields = dict(asset.keyframe_fields)
        for name in ("time", "ctrl", "act", "mpos"):
            if any(abs(value) > fp32_max for value in fields.get(name, ())):
                raise ValueError(f"{asset.name}: selected keyframe {name} exceeds FP32 range")
        if "time" in fields:
            clocks.add(fields["time"][0])
        root = ET.fromstring(asset.model_xml)
        from ._mjcf_declarations import assign_anonymous_names
        assign_anonymous_names(root)
        commands, activations = fields.get("ctrl", ()), fields.get("act", ())
        source_start = 0
        for i, node in enumerate(root.findall("actuator/*")):
            col, adr, width = slots[f"{asset.name}::{node.attrib['name']}"]
            if i < len(commands):
                ctrl.append((col, commands[i]))
            act.extend(enumerate(activations[source_start:source_start+width], start=adr))
            source_start += width
        mocap.extend(_mocap_rows(root, asset, fields, mocap_slots))
    if len(clocks) > 1:
        raise ValueError("selected MJCF keyframes in one world require the same initial time")
    reset = KeyframeReset(next(iter(clocks), 0.), tuple(ctrl), tuple(act), tuple(mocap))
    return replace(template, compilation=replace(compiled, keyframe_reset=reset))
