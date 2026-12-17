"""Lower the autonomous MJCF scalar profile directly to retained bodies."""

import numpy as np

from .._joint_constraints import DEFAULT_IMP, DEFAULT_REF, JointConstraint
from ..dynamics.rotation import matrix_quaternion, quaternion_matrix
from ._mjcf_geometry import MjcfGeometry
from ._phycore_fixed import FixedArticulation, FixedBody
from ._robot_xml import _attributes, _child, _children, _name, _numbers
from .native_frames import NativeJointFrame
from .phycore_actuators import read_mjcf_actuators
from .phycore_equalities import ImportedEqualities, NativeJointEquality, NativeSiteEquality
from .phycore_tendons import read_mjcf_tendons
from .primitive_phycore import NativeBodyConnect, NativeBodyWeld

_ZERO = (0., 0., 0.)
_IDENTITY = (0., 0., 0., 1.)


def _pose(element, name):
    position = _numbers(element, "pos", 3, name, _ZERO)
    wxyz = _numbers(element, "quat", 4, name, (1., 0., 0., 0.))
    norm = np.linalg.norm(wxyz)
    if not np.isfinite(norm) or norm == 0.:
        raise ValueError(f"{name}: expected a nonzero quaternion")
    return tuple(position), tuple(wxyz[[1, 2, 3, 0]] / norm)


def _nonnegative(element, key, label, default):
    value = float(_numbers(element, key, 1, label, (default,))[0])
    if value < 0.:
        raise ValueError(f"{label}: {key} must be nonnegative")
    return value


def _structure(root):
    _attributes(root, {"model"}, "MJCF")
    _children(root, {"compiler", "option", "worldbody", "equality", "tendon", "actuator", "asset", "default", "contact"}, "MJCF scalar profile")
    # Imported assets share the simulation world. Its gravity and timestep own the run.
    option = _child(root, "option", "MJCF", required=False)
    if option is not None:
        _attributes(option, {"gravity", "timestep"}, "imported MJCF option")
        _children(option, set(), "imported MJCF option")
        if "gravity" in option.attrib:
            _numbers(option, "gravity", 3, "MJCF option")
        if "timestep" in option.attrib and _numbers(option, "timestep", 1, "MJCF option")[0] <= 0.:
            raise ValueError("MJCF option timestep must be positive")
    compiler = _child(root, "compiler", "MJCF", required=False)
    angle = "degree"
    if compiler is not None:
        _attributes(compiler, {"angle", "autolimits", "meshdir", "assetdir", "strippath", "eulerseq",
                               "inertiafromgeom", "inertiagrouprange"}, "MJCF compiler")
        _children(compiler, {"lengthrange"}, "MJCF compiler")
        angle = compiler.get("angle", angle)
    if angle not in {"degree", "radian"}:
        raise ValueError("MJCF angle must be degree or radian")
    world = _child(root, "worldbody", "MJCF")
    _attributes(world, set(), "MJCF worldbody")
    _children(world, {"body", "site", "geom"}, "MJCF scalar worldbody")
    return world, angle


def _autolimits(root):
    compiler = root.find("compiler")
    value = compiler.get("autolimits", "true") if compiler is not None else "true"
    if value not in {"true", "false"}:
        raise ValueError("MJCF compiler autolimits must be true or false")
    return value == "true"


def joint_constraint(element, ke=None, kd=None, *, native_default=True):
    """Preserve MJCF vector prefixes after class expansion, including direct solref."""
    def vector(field, default):
        if field not in element.attrib:
            return None if default == DEFAULT_REF else default
        width = len(element.attrib[field].split())
        if not 1 <= width <= len(default):
            raise ValueError(f"invalid MJCF joint {field} width")
        values = tuple(_numbers(element, field, width, element.get("name"))) + default[width:]
        if any(abs(x) > np.finfo(np.float32).max for x in values):
            raise ValueError(f"joint {field} must fit FP32")
        if default == DEFAULT_REF and (values[0] > 0.) != (values[1] > 0.):
            raise ValueError(f"invalid mixed sign joint {field}")
        return values

    return JointConstraint.from_gains(
        ke, kd, native_default=native_default, limit_ref=vector("solreflimit", DEFAULT_REF),
        limit_imp=vector("solimplimit", DEFAULT_IMP),
        friction_ref=vector("solreffriction", DEFAULT_REF) or DEFAULT_REF,
        friction_imp=vector("solimpfriction", DEFAULT_IMP),
    )


def _read_joint(element, angle, autolimits):
    name = _name(element, "name", "MJCF joint")
    _children(element, set(), name)
    if element.tag == "freejoint":
        _attributes(element, {"name"}, name)
        return name, "free", _ZERO, (0., 0., 1.), None, 0., 0., 0.
    _attributes(element, {"name", "type", "pos", "axis", "range", "limited",
                          "damping", "frictionloss", "armature", "solreflimit", "solimplimit",
                          "solreffriction", "solimpfriction"}, name)
    kind = element.get("type", "hinge")
    if kind not in {"free", "ball", "slide", "hinge"}:
        raise NotImplementedError(f"{name}: unsupported MJCF joint type {kind!r}")
    anchor = tuple(_numbers(element, "pos", 3, name, _ZERO))
    axis = np.asarray(_numbers(element, "axis", 3, name, (0., 0., 1.)))
    norm = np.linalg.norm(axis)
    if not np.isfinite(norm) or norm <= 0.:
        raise ValueError(f"{name}: invalid joint axis")
    limit = element.get("limited", "auto")
    has_range = "range" in element.attrib
    if limit not in {"auto", "true", "false"} or (limit == "auto" and has_range and not autolimits):
        raise ValueError(f"{name}: invalid MJCF limited/autolimits declaration")
    bounds = None
    if limit == "true" or limit == "auto" and has_range:
        values = _numbers(element, "range", 2, name)
        if angle == "degree" and kind in {"hinge", "ball"}:
            values = np.deg2rad(values)
        bounds = tuple(map(float, values))
        if bounds[0] >= bounds[1] or (kind == "ball" and bounds[0] != 0.):
            raise ValueError(f"{name}: invalid MJCF joint range")
    armature, friction, damping = (_nonnegative(element, key, name, 0.)
                                  for key in ("armature", "frictionloss", "damping"))
    if kind == "free" and (any(anchor) or bounds is not None or armature or friction or damping):
        raise NotImplementedError(f"{name}: free joints require a default anchor and passive parameters")
    return name, kind, anchor, tuple(axis / norm), bounds, armature, friction, damping


def _joint(element, angle, autolimits):
    name, kind, anchor, axis, limits, *_ = _read_joint(element, angle, autolimits)
    if any(anchor) or kind not in {"hinge", "slide"}:
        raise ValueError(f"{name}: expected scalar body-origin MJCF joint")
    kind = ("continuous" if limits is None else "revolute") if kind == "hinge" else "prismatic"
    return name, kind, axis, *(limits or (None, None))


def read_mjcf_scalar_joint_catalog(root):
    """Read the same scalar names and ranges used by the native compiler."""
    world, angle = _structure(root)
    autolimits = _autolimits(root)
    rows = []
    for body in world.iter("body"):
        joint = _child(body, "joint", "MJCF scalar body", required=False)
        if joint is not None:
            name, kind, _, lower, upper = _joint(joint, angle, autolimits)
            rows.append((name, "revolute" if kind == "continuous" else kind,
                         -float("inf") if lower is None else lower,
                         float("inf") if upper is None else upper))
    if len({row[0] for row in rows}) != len(rows):
        raise ValueError("duplicate MJCF joint name")
    return tuple(rows)


def _equalities(root, asset, body_names, site_names, tendons):
    equality = _child(root, "equality", "MJCF", required=False)
    if equality is None:
        return ImportedEqualities()
    _attributes(equality, set(), "MJCF equality")
    _children(equality, {"joint", "weld", "connect", "tendon"}, "MJCF equality")
    joints, welds, connects, site_equalities, metadata = [], [], [], [], []
    names = set()
    prefix = f"{asset.name}::"
    tendon_names = {row.name for row in tendons}
    tendon_rows = []
    asset_position = np.asarray(asset.position)
    asset_rotation = quaternion_matrix(np.asarray([asset.orientation_xyzw]))[0]
    for index, item in enumerate(equality):
        kind = item.tag
        local = _name(item, "name", "MJCF equality") if "name" in item.attrib else f"__equality_{index}"
        label = prefix + local
        if label in names:
            raise ValueError(f"{label}: duplicate equality name")
        names.add(label)
        allowed = {"name", "active", "solref", "solimp"}
        if kind in {"joint", "tendon"}:
            allowed.update({f"{kind}1", f"{kind}2", "polycoef"})
        else:
            allowed.update({"body1", "body2", "site1", "site2", "anchor"})
            if kind == "weld":
                allowed.update({"relpose", "torquescale"})
        _attributes(item, allowed, label)
        _children(item, set(), label)
        active = item.get("active", "true")
        if active not in {"true", "false"}:
            raise ValueError(f"{label}: active must be true or false")
        enabled = active == "true"
        solref = tuple(_numbers(item, "solref", 2, label)) if "solref" in item.attrib else None
        solimp = tuple(_numbers(item, "solimp", 5, label)) if "solimp" in item.attrib else None
        if any(abs(x) > np.finfo(np.float32).max for x in (*(solref or ()), *(solimp or ()))):
            raise ValueError(f"{label}: equality parameters exceed the float32 range")
        polynomial = kind in {"joint", "tendon"}
        desc = {"name": label, "type": f"{kind}_equality" if polynomial else kind, "source": "mjcf"}
        if polynomial:
            first = prefix + _name(item, f"{kind}1", label)
            second = prefix + _name(item, f"{kind}2", label) if f"{kind}2" in item.attrib else None
            coefficients = tuple(_numbers(item, "polycoef", 5, label, (0., 1., 0., 0., 0.)))
            if kind == "joint":
                joints.append(NativeJointEquality(label, first, second, coefficients, enabled, solref, solimp))
            else:
                if (first not in tendon_names or first == second
                        or second is not None and second not in tendon_names):
                    raise ValueError(f"{label}: expected distinct tendon references")
                if max(map(abs, coefficients)) > np.finfo(np.float32).max:
                    raise ValueError(f"{label}: polynomial coefficients exceed FP32 range")
                tendon_rows.append((label, first, second, coefficients, enabled, solref, solimp))
            desc.update({f"{kind}1": first, f"{kind}2": second})
        elif "site1" in item.attrib or "site2" in item.attrib:
            if {"body1", "body2", "anchor", "relpose"} & item.attrib.keys():
                raise ValueError(f"{label}: use either body or site equality endpoints")
            first, second = (_name(item, key, label) for key in ("site1", "site2"))
            if first == second or first not in site_names or second not in site_names:
                raise ValueError(f"{label}: expected distinct site references")
            scale = _nonnegative(item, "torquescale", label, 1.)
            if scale > np.finfo(np.float32).max:
                raise ValueError(f"{label}: torque scale exceeds the float32 range")
            site_equalities.append(NativeSiteEquality(label, kind, prefix + first, prefix + second,
                                                      enabled, scale, solref, solimp))
            desc.update(site1=prefix + first, site2=prefix + second,
                        anchor_frame="site1_body" if kind == "connect" else "site2_body")
        else:
            first = _name(item, "body1", label)
            second = item.get("body2")
            endpoints = []
            for name in (first, second):
                if name in {None, "world"}:
                    endpoints.append(None)
                elif name in body_names:
                    endpoints.append(prefix + name)
                else:
                    raise ValueError(f"{label}: unknown body {name!r}")
            desc.update(body1=endpoints[0] or "world", body2=endpoints[1] or "world",
                        anchor_frame="body1" if kind == "connect" else "body2")
            if kind == "connect":
                anchor = _numbers(item, "anchor", 3, label)
                if endpoints[0] is None:
                    anchor = asset_position + asset_rotation @ anchor
                connects.append(NativeBodyConnect(label, *endpoints, tuple(anchor), enabled, solref, solimp))
            else:
                anchor = _numbers(item, "anchor", 3, label, _ZERO)
                if endpoints[1] is None:
                    anchor = asset_position + asset_rotation @ anchor
                rel = _numbers(item, "relpose", 7, label, (0.,) * 7)
                relative = None
                if np.any(rel[3:]):
                    position = rel[:3]
                    quat = rel[[4, 5, 6, 3]]
                    quat = quat / np.linalg.norm(quat)
                    rotation = quaternion_matrix(quat[None])[0]
                    if endpoints[0] is None:
                        position = asset_position + asset_rotation @ position
                        rotation = asset_rotation @ rotation
                    elif endpoints[1] is None:
                        rotation = rotation @ asset_rotation.T
                        position = position - rotation @ asset_position
                    relative = tuple(position), tuple(matrix_quaternion(rotation))
                welds.append(NativeBodyWeld(label, *endpoints, tuple(anchor), relative,
                                            _nonnegative(item, "torquescale", label, 1.),
                                            enabled, solref, solimp, allow_zero_torque=True))
        metadata.append(tuple(desc.items()))
    return ImportedEqualities(tuple(joints), tuple(welds), tuple(connects),
                              tuple(site_equalities), tuple(metadata), tuple(tendon_rows))


def _inertia(body, name, parts, geometry):
    element = _child(body, "inertial", name, required=False)
    if geometry.inertia_mode == "true" or (element is None and geometry.inertia_mode == "auto"):
        from ._mjcf_geom_inertia import infer_geom_inertia

        return infer_geom_inertia(name, parts, group_range=geometry.group_range)
    if element is None:
        if body.find("joint") is not None or body.find("freejoint") is not None:
            raise NotImplementedError(f"{name}: autonomous MJCF requires explicit inertia")
        return 0., _ZERO, _ZERO, _IDENTITY
    _attributes(element, {"pos", "quat", "mass", "diaginertia"}, name)
    _children(element, set(), name)
    center, rotation = _pose(element, name)
    mass = _nonnegative(element, "mass", name, 0.)
    moments = tuple(_numbers(element, "diaginertia", 3, name))
    if mass <= 0. or min(moments) <= 0. or 2. * max(moments) > sum(moments):
        raise ValueError(f"{name}: invalid mass or principal moments")
    return mass, center, moments, rotation


def read_site(node, body, asset, base_rotation, names):
    name = _name(node, "name", "MJCF site")
    if name in names:
        raise ValueError(f"duplicate MJCF site name {name!r}")
    names.add(name)
    _attributes(node, {"name", "pos", "quat", "size", "type", "group", "rgba", "material"}, name)
    _children(node, set(), name)
    position, rotation = _pose(node, name)
    if body is None:
        position = tuple(np.asarray(asset.position) + base_rotation @ position)
        rotation = tuple(matrix_quaternion(base_rotation @ quaternion_matrix(np.asarray([rotation]))[0]))
    return f"{asset.name}::{name}", body, position, rotation


def read_mjcf_articulation(asset, root):
    """Return native declarations and source joint frames without importing MuJoCo."""
    world, angle = _structure(root)
    autolimits = _autolimits(root)
    geometry = MjcfGeometry(root, asset)
    bodies, joints, parents, joint_bodies, measures, geoms, frames = [], [], [], [], [], [], []
    sites, site_names = [], set()
    friction = dict(asset.body_friction)
    body_names, colliding = set(), set()
    base = quaternion_matrix(np.asarray([asset.orientation_xyzw]))[0]

    def visit(node, parent, ancestor, inherited):
        name = _name(node, "name", "MJCF body")
        if name in body_names:
            raise ValueError(f"duplicate MJCF body name {name!r}")
        body_names.add(name)
        _attributes(node, {"name", "pos", "quat", "childclass"}, name)
        _children(node, {"body", "joint", "inertial", "geom", "site"}, name)
        public = f"{asset.name}::{name}"
        position, rotation = _pose(node, name)
        if parent == 0:
            position = tuple(np.asarray(asset.position) + base @ position)
            rotation = tuple(matrix_quaternion(base @ quaternion_matrix(np.asarray([rotation]))[0]))
        joint = _child(node, "joint", name, required=False)
        body = len(bodies) + 1
        dof = -1
        if joint is not None:
            row = _joint(joint, angle, autolimits)
            dof = len(joints)
            joints.append(row)
            parents.append(ancestor)
            joint_bodies.append(body)
            measures.append(tuple(_nonnegative(joint, key, row[0], 0.)
                                  for key in ("damping", "frictionloss", "armature")))
            frames.append(NativeJointFrame(asset.name, row[0],
                "revolute" if row[1] == "continuous" else row[1],
                bodies[parent - 1].name if parent else "world", public,
                (*position, *rotation),
                (*_ZERO, *_IDENTITY), row[2]))
        inherited = node.get("childclass", inherited)
        parts = []
        for geom in node.findall("geom"):
            label = f"{asset.name}::{geom.get('name') or f'__geoms_{len(geometry.instances)}'}"
            effective, shape, collision = geometry.read(geom, label, public, friction.get(name), inherited)
            parts.append((effective, shape))
            if collision:
                colliding.add(name)
                geoms.append(geometry.collision_row(shape, body))
        bodies.append(FixedBody(public, parent, dof, position, rotation, *_inertia(node, name, parts, geometry)))
        for site in node.findall("site"):
            sites.append(read_site(site, public, asset, base, site_names))
        for child in node.findall("body"):
            visit(child, body, dof if dof >= 0 else ancestor, inherited)

    for i, element in enumerate(world.findall("geom")):
        local = element.get("name") or f"__world_geom_{i}"
        _, shape, collision = geometry.read(element, f"{asset.name}::{local}", None, None)
        if collision:
            geoms.append(geometry.collision_row(shape, 0))
    for site in world.findall("site"):
        sites.append(read_site(site, None, asset, base, site_names))
    for node in world.findall("body"):
        visit(node, 0, -1, "main")
    if not joints or len({row[0] for row in joints}) != len(joints):
        raise ValueError("autonomous MJCF requires unique scalar joint names")
    if friction.keys() - colliding:
        raise ValueError("autonomous body friction requires a colliding source body")
    names, kinds, axes, lower, upper = zip(*joints, strict=True)
    damping, frictionloss, armatures = zip(*measures, strict=True)
    unspecified = (None,) * len(names)
    model = FixedArticulation(
        root.get("model", ""), tuple(bodies), names, kinds, axes, tuple(parents),
        lower, upper, unspecified, unspecified, damping, frictionloss, tuple(joint_bodies),
        (), tuple(geoms), geometry.collision_meshes(), (), False,
    )
    prefix = f"{asset.name}::"
    geom_types = {name.removeprefix(prefix): kind for name, _, kind, *_ in geoms}
    if len(geom_types) != len(geoms):
        raise ValueError("duplicate MJCF geometry name")
    tendons = read_mjcf_tendons(root, asset.name, set(names), site_names, geom_types,
                               autolimits=autolimits)
    tendon_actuators, spatial_actuators = read_mjcf_actuators(
        root, asset.name, tendons, site_names, body_names, names, autolimits=autolimits,
        joint_bounds={name: None if lo is None else (lo, hi)
                      for name, lo, hi in zip(names, lower, upper, strict=True)},
    )
    return (model, tuple(frames), armatures, tuple(sites),
            _equalities(root, asset, body_names, site_names, tendons), tendons,
            tendon_actuators, spatial_actuators, geometry.visual_scene())
