"""Resolve authored MJCF declarations before choosing a multibody lowering path."""

import numpy as np

from ._robot_xml import _attributes, _child, _children, _numbers


def assign_anonymous_names(xml):
    """Assign internal identities to declarations, never to references or defaults."""
    bodies = list(xml.findall("worldbody//body"))
    groups = {
        "body": bodies,
        "joint": [node for body in bodies for node in body if node.tag in {"joint", "freejoint"}],
        "actuator": xml.findall("actuator/*"),
        "tendon": xml.findall("tendon/*"),
    }
    if all(node.get("name") for nodes in groups.values() for node in nodes):
        return
    # Reserve reference strings as well as declared names. An invalid reference
    # must not accidentally acquire a target when an anonymous object is named.
    reserved = {word for node in xml.iter() for value in node.attrib.values() for word in value.split()}
    free_parents = {joint: body for body in bodies for joint in body.findall("freejoint")}
    for kind, nodes in groups.items():
        for index, node in enumerate(nodes):
            if node.get("name"):
                continue
            if node.tag == "freejoint":
                # Preserve the established public label for a named body's free joint.
                name = free_parents[node].get("name") + "_free"
            else:
                name = f"__phymeo_{kind}_{index}"
            while name in reserved:
                name += "_"
            node.set("name", name)
            reserved.add(name)


def expand_articulation_defaults(xml):
    """Resolve joint/site defaults alongside the geometry compiler's class hierarchy."""
    from ._mjcf_contact import apply_defaults

    assign_anonymous_names(xml)
    classes = {"main": {}}

    def visit_class(node, parent):
        name = node.get("class", "main")
        values = parent.copy()
        for tag in ("joint", "site", "geom", "pair"):
            rows = node.findall(tag)
            if len(rows) > 1:
                raise ValueError(f"{name}: duplicate {tag} default")
            for row in rows:
                _children(row, set(), name)
                values[tag] = apply_defaults(tag, values.get(tag, {}), row.attrib)
                node.remove(row)
        classes[name] = values
        for child in node.findall("default"):
            visit_class(child, values)

    for node in xml.findall("default"):
        visit_class(node, {})

    def resolve(node, inherited):
        selected = node.attrib.pop("class", inherited)
        if selected not in classes:
            raise ValueError(f"unknown MJCF default class {selected!r}")
        node.attrib = apply_defaults(node.tag, classes[selected].get(node.tag, {}), node.attrib)

    def visit_body(body, inherited):
        selected = body.get("childclass", inherited)
        for node in body:
            if node.tag == "body":
                visit_body(node, selected)
            elif node.tag in {"site", "joint", "geom"}:
                resolve(node, selected)

    world = xml.find("worldbody")
    if world is not None:
        visit_body(world, "main")
    # Anonymous geoms needing explicit mask rows need a stable binding name.
    masked = [g for g in xml.findall("worldbody//geom") if not g.get("name")
              and tuple(int(g.get(k, "1")) for k in ("contype", "conaffinity")) not in {(0, 0), (1, 1)}]
    if masked:
        reserved = {v for n in xml.iter() for v in n.attrib.values()}
        for index, geom in enumerate(masked):
            name = f"__phymeo_masked_geom_{index}"
            while name in reserved:
                name += "_"
            reserved.add(name)
            geom.set("name", name)
    for pair in xml.findall("contact/pair"):
        resolve(pair, "main")
    for item in xml.findall("actuator/*[@class]"):
        # Actuator default declarations are checked by MjcfGeometry.
        resolve(item, "main")


def consume_observers(xml, asset):
    """Keep IMU and saved poses as import metadata; neither changes first-step dynamics."""
    notes = []
    sites = {node.get("name") for node in xml.findall("worldbody//site") if node.get("name")}
    sensors = _child(xml, "sensor", asset, required=False)
    if sensors is not None:
        _attributes(sensors, set(), asset)
        _children(sensors, {"gyro", "accelerometer"}, asset)
        for sensor in sensors:
            _attributes(sensor, {"name", "site", "cutoff", "noise"}, asset)
            _children(sensor, set(), asset)
            if sensor.get("site") not in sites:
                raise ValueError(f"{asset}: unknown IMU site {sensor.get('site')!r}")
            for field in ("cutoff", "noise"):
                if _numbers(sensor, field, 1, asset, (0.,))[0] < 0:
                    raise ValueError(f"{asset}: negative IMU {field}")
            notes.append(f"{asset}: MJCF {sensor.tag} {dict(sensor.attrib)} retained as metadata")
        xml.remove(sensors)
    frames = read_keyframes(xml, asset)
    for name, values in frames:
        notes.append(f"{asset}: MJCF key {name!r} {values} retained as metadata")
    for block in xml.findall("keyframe"):
        xml.remove(block)
    return notes, frames


def joint_layout(xml):
    widths = {"free": (7, 6), "ball": (4, 3), "hinge": (1, 1), "slide": (1, 1)}
    result = []
    for body in xml.findall("worldbody//body"):
        for joint in body:
            if joint.tag in {"joint", "freejoint"}:
                kind = "free" if joint.tag == "freejoint" else joint.get("type", "hinge")
                if kind not in widths:
                    raise ValueError(f"unknown MJCF joint type {kind!r}")
                result.append((joint.get("name"), *widths[kind]))
    return result


def read_keyframes(xml, asset):
    """Read finite prefixes. MuJoCo 4.1 fills omitted suffixes from reset data."""
    blocks = xml.findall("keyframe")
    if not blocks:
        return ()
    joints = joint_layout(xml)
    nmocap = len(xml.findall("worldbody//body[@mocap='true']"))
    sizes = {"qpos": sum(q for _, q, _ in joints), "qvel": sum(v for _, _, v in joints),
             "time": 1, "ctrl": len(xml.findall("actuator/*")), "mpos": 3*nmocap, "mquat": 4*nmocap}
    frames = []
    names = set()
    for block in blocks:
        _attributes(block, set(), asset)
        _children(block, {"key"}, asset)
        for key in block:
            _attributes(key, {"name", "act", *sizes}, asset)
            _children(key, set(), asset)
            name = key.get("name")
            if name and name in names:
                raise ValueError(f"{asset}: duplicate MJCF keyframe {name!r}")
            names.add(name)
            fields = {}
            for field, raw in key.attrib.items():
                if field == "name":
                    continue
                width = len(raw.split())
                if (field in sizes and width > sizes[field]) or (field == "time" and width != 1):
                    raise ValueError(f"{asset}: keyframe {name!r} invalid {field} size, expected {sizes[field]}, got {width}")
                fields[field] = tuple(map(float, _numbers(key, field, width, asset)))
            frames.append((name, fields))
    return frames


def validate_keyframe_activations(frames, actuators, asset):
    if not any(fields.get("act") for _, fields in frames):
        return
    na = sum(row.general.activation_count for row in actuators if row.general is not None)
    for name, fields in frames:
        count = len(fields.get("act", ()))
        if count > na:
            raise ValueError(f"{asset}: keyframe {name!r} invalid act size, expected {na}, got {count}")


def keyframe_state(xml, asset, selection, slices, initial_q, initial_qd):
    """Fold a source-order key into the asset's public coordinates, by joint identity."""
    expand_articulation_defaults(xml)
    frames = read_keyframes(xml, asset)
    if isinstance(selection, str):
        matches = [fields for name, fields in frames if name == selection]
        if not matches:
            raise ValueError(f"{asset}: unknown MJCF keyframe {selection!r}")
        fields = matches[0]
    elif type(selection) is int and 0 <= selection < len(frames):
        fields = frames[selection][1]
    else:
        raise ValueError(f"{asset}: invalid MJCF keyframe selector {selection!r}")
    q, v = initial_q.copy(), initial_qd.copy()
    source_q = fields.get("qpos", ())
    source_v = fields.get("qvel", ())
    iq = iv = 0
    for name, nq, nv in joint_layout(xml):
        qs, vs = slices[name]
        if (qs.stop - qs.start, vs.stop - vs.start) != (nq, nv):
            raise ValueError(f"{asset}: keyframe coordinate layout differs for {name!r}")
        native = q[qs].copy()
        if nq in (4, 7):
            native[-4:] = np.roll(native[-4:], 1)
        prefix = source_q[iq:iq+nq]
        native[:len(prefix)] = prefix
        if nq in (4, 7):
            quat = native[-4:]
            norm = np.linalg.norm(quat)
            native[-4:] = np.roll(quat/norm, -1) if norm > 1e-15 else (0., 0., 0., 1.)
        q[qs] = native
        prefix = source_v[iv:iv+nv]
        v[vs.start:vs.start+len(prefix)] = prefix
        iq += nq
        iv += nv
    return q, v, tuple((name, value) for name, value in fields.items() if name not in {"qpos", "qvel"})
