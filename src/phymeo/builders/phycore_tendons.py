"""MJCF tendon inputs and reference geometry for autonomous compilation."""

from dataclasses import dataclass

import numpy as np

from ..dynamics.rotation import quaternion_matrix
from ._robot_xml import _attributes, _child, _children, _name, _numbers


@dataclass(frozen=True)
class NativeTendon:
    name: str
    kind: str
    path: tuple
    limits: tuple | None
    margin: float
    solref: tuple | None
    solimp: tuple | None
    stiffness: float = 0.
    damping: float = 0.
    friction: float = 0.
    springlength: tuple | None = None
    friction_ref: tuple | None = None
    friction_imp: tuple | None = None
    stiffnesspoly: tuple = (0., 0.)
    dampingpoly: tuple = (0., 0.)
    armature: float = 0.


def _polynomial(item, attr, name):
    width = len(item.get(attr, "0").split())
    if not 1 <= width <= 3:
        raise ValueError(f"{name}: {attr} requires one to three coefficients")
    return (*_numbers(item, attr, width, name, (0.,)), *((0.,) * (3 - width)))


def read_mjcf_tendons(root, instance, joint_names, site_names, geom_types, *, autolimits):
    group = _child(root, "tendon", "MJCF", required=False)
    if group is None:
        return ()
    _attributes(group, set(), "MJCF tendon")
    _children(group, {"fixed", "spatial"}, "MJCF tendon")
    result = []
    names = set()
    for item in group:
        name = f"{instance}::{_name(item, 'name', 'tendon')}"
        if name in names:
            raise ValueError(f"{name}: duplicate tendon")
        names.add(name)
        _attributes(item, {"name", "limited", "range", "margin", "solreflimit", "solimplimit",
                           "stiffness", "damping", "frictionloss", "springlength",
                           "solreffriction", "solimpfriction", "armature"}, name)
        fixed = item.tag == "fixed"
        _children(item, {"joint"} if fixed else {"site", "geom", "pulley"}, name)
        if len(item) < (1 if fixed else 2):
            raise ValueError(f"{name}: incomplete tendon path")
        path = []
        for point in item:
            tag = point.tag
            attributes = {"joint": {"joint", "coef"}, "site": {"site"},
                          "geom": {"geom", "sidesite"}, "pulley": {"divisor"}}
            _attributes(point, attributes[tag], name)
            _children(point, set(), name)
            if tag == "pulley":
                divisor = float(_numbers(point, "divisor", 1, name)[0])
                if not 1. / np.finfo(np.float32).max <= divisor <= np.finfo(np.float32).max:
                    raise ValueError(f"{name}: pulley divisor must have a positive finite FP32 reciprocal")
                path.append((tag, None, divisor))
                continue
            target = _name(point, tag, name)
            source = {"joint": joint_names, "site": site_names, "geom": geom_types}[tag]
            if target not in source:
                raise ValueError(f"{name}: unknown {tag} {target!r}")
            parameter = float(_numbers(point, "coef", 1, name)[0]) if fixed else 0.
            if tag == "geom":
                if geom_types[target] not in {"sphere", "cylinder"}:
                    raise ValueError(f"{name}: tendon wrapping requires a sphere or cylinder")
                tag = geom_types[target]
                side = point.get("sidesite")
                if side is not None and side not in site_names:
                    raise ValueError(f"{name}: unknown sidesite {side!r}")
                parameter = f"{instance}::{side}" if side is not None else None
            path.append((tag, f"{instance}::{target}", parameter))
        if not fixed:
            _validate_spatial_path(path, name)
        limited = item.get("limited", "auto")
        if limited not in {"true", "false", "auto"}:
            raise ValueError(f"{name}: invalid limited value")
        bounds = tuple(_numbers(item, "range", 2, name)) if "range" in item.attrib else None
        if bounds is not None and limited == "auto" and not autolimits:
            raise ValueError(f"{name}: range requires explicit limited with autolimits disabled")
        if limited == "true" and bounds is None:
            raise ValueError(f"{name}: limited tendon requires range")
        if bounds is not None and (bounds[0] >= bounds[1] or (not fixed and bounds[0] < 0.)):
            raise ValueError(f"{name}: invalid tendon range")
        margin = float(_numbers(item, "margin", 1, name, (0.,))[0])
        if margin < 0.:
            raise ValueError(f"{name}: margin must be nonnegative")
        solref = (tuple(_numbers(item, "solreflimit", 2, name))
                  if "solreflimit" in item.attrib else None)
        solimp = (tuple(_numbers(item, "solimplimit", 5, name))
                  if "solimplimit" in item.attrib else None)
        stiffness, *stiffnesspoly = _polynomial(item, "stiffness", name)
        damping, *dampingpoly = _polynomial(item, "damping", name)
        friction, armature = (
            float(_numbers(item, key, 1, name, (0.,))[0])
            for key in ("frictionloss", "armature")
        )
        if min(stiffness, damping, friction, armature) < 0.:
            raise ValueError(f"{name}: tendon passive coefficients must be nonnegative")
        springlength = None
        if "springlength" in item.attrib:
            width = len(item.get("springlength").split())
            if width not in (1, 2):
                raise ValueError(f"{name}: springlength requires one or two values")
            rest = tuple(_numbers(item, "springlength", width, name))
            springlength = (rest[0], rest[-1])
            if springlength == (-1., -1.):
                springlength = None
            elif rest[0] > rest[-1] or (not fixed and rest[0] < 0.):
                raise ValueError(f"{name}: invalid springlength")
        friction_ref = (tuple(_numbers(item, "solreffriction", 2, name))
                        if "solreffriction" in item.attrib else None)
        friction_imp = (tuple(_numbers(item, "solimpfriction", 5, name))
                        if "solimpfriction" in item.attrib else None)
        numeric = [margin, stiffness, damping, friction, armature, *stiffnesspoly, *dampingpoly,
                   *(bounds or ()), *(solref or ()),
                   *(solimp or ()), *(springlength or ()), *(friction_ref or ()), *(friction_imp or ())]
        numeric.extend(p for tag, _, p in path if tag in {"joint", "pulley"})
        if max(map(abs, numeric)) > np.finfo(np.float32).max:
            raise ValueError(f"{name}: parameters exceed the float32 range")
        result.append(NativeTendon(name, item.tag, tuple(path),
                                  bounds if limited != "false" else None, margin, solref, solimp,
                                  stiffness, damping, friction, springlength, friction_ref, friction_imp,
                                  tuple(stiffnesspoly), tuple(dampingpoly), armature))
    return tuple(result)


def _validate_spatial_path(path, name):
    branch = []
    branches = []
    for index, row in enumerate(path):
        if row[0] == "pulley":
            if branch:
                branches.append(branch)
            elif index:
                raise ValueError(f"{name}: empty pulley branch")
            branch = []
        else:
            branch.append(row[0])
    branches.append(branch)
    for branch in branches:
        if len(branch) < 2 or branch[0] != "site" or branch[-1] != "site":
            raise ValueError(f"{name}: every spatial branch must start and end at a site")
        if any(kind != "site" and (branch[i - 1] != "site" or branch[i + 1] != "site")
               for i, kind in enumerate(branch[1:-1], 1)):
            raise ValueError(f"{name}: a wrapping geometry requires adjacent sites")


def reference_tendon_paths(tendons, bodies, fixed_joints, sites, geometries,
                           positions, rotations, linear, angular):
    """Prepare native path indices and reference Jacobians."""
    site_ids = {name: i for i, (name, *_rest) in enumerate(sites)}
    body_ids = {body.name: i for i, body in enumerate(bodies, 1)}
    geom_ids = {row[0]: i for i, row in enumerate(geometries)}

    def site_point(index):
        _, owner, local, _ = sites[index]
        body = body_ids.get(owner, 0)
        return body, positions[body] + rotations[body] @ local

    def point_jacobian(body, point):
        if not body:
            return np.zeros_like(linear[0])
        center = positions[body] + rotations[body] @ getattr(bodies[body - 1], "com", (0., 0., 0.))
        return linear[body - 1] + np.cross(angular[body - 1].T, point - center).T

    rows = []
    for tendon in tendons:
        length = 0.
        jacobian = np.zeros(linear[0].shape[1])
        if tendon.kind == "fixed":
            path = tuple((tag, fixed_joints[name][0], coefficient) for tag, name, coefficient in tendon.path)
            dofs = tuple(fixed_joints[name][1] for _, name, _ in tendon.path)
            for dof, (_, _, coefficient) in zip(dofs, path, strict=True):
                jacobian[dof] += coefficient
            columns = tuple(sorted(set(dofs)))
        else:
            path = tuple(
                (tag, -1, parameter) if tag == "pulley" else
                (tag, site_ids[name], 0.) if tag == "site" else
                (tag, geom_ids[name], site_ids.get(parameter, -1))
                for tag, name, parameter in tendon.path
            )
            active = set()
            for tag, index, _ in path:
                body = (site_point(index)[0] if tag == "site" else
                        int(geometries[index][1]) if tag != "pulley" else 0)
                if body:
                    active.update(np.flatnonzero(np.any(linear[body - 1] != 0., axis=0)
                                                 | np.any(angular[body - 1] != 0., axis=0)))
            rate = 1.
            for i, (tag, index, parameter) in enumerate(path):
                if tag == "pulley":
                    rate = 1. / parameter
                elif tag == "site" and i + 1 < len(path) and path[i + 1][0] == "site":
                    first, last = site_point(index), site_point(path[i + 1][1])
                    distance, slope = _segment(first, last, point_jacobian)
                    length += rate * distance
                    jacobian += rate * slope
                elif tag in {"sphere", "cylinder"}:
                    from .._multibody.tendon_reference import reference_wraps

                    first, last = site_point(path[i - 1][1]), site_point(path[i + 1][1])
                    _, body, _, size, local, orientation, *_ = geometries[index]
                    center = positions[body] + rotations[body] @ local
                    basis = rotations[body] @ quaternion_matrix(np.asarray([orientation]))[0]
                    side = site_point(parameter)[1] if parameter >= 0 else None
                    arc, a, b = reference_wraps(((first[1], last[1], center, basis, size[0], tag, side),))[0]
                    segments = ((first, last),) if arc < 0. else ((first, (body, a)), ((body, b), last))
                    if arc >= 0.:
                        length += rate * arc
                    for start, end in segments:
                        distance, slope = _segment(start, end, point_jacobian)
                        length += rate * distance
                        jacobian += rate * slope
            columns = tuple(sorted(active))
        rows.append((tendon, path, columns, length, jacobian))
    return tuple(rows)


def add_tendon_armature(matrix, paths):
    for tendon, _, _, _, jacobian in paths:
        if tendon.armature:
            matrix += tendon.armature * np.outer(jacobian, jacobian)


def reference_tendon_parameters(paths, inverse):
    rows = []
    for tendon, path, columns, length, jacobian in paths:
        acceleration = inverse @ jacobian
        weight = float(jacobian @ acceleration)
        if not columns or not np.isfinite((length, weight)).all() or weight < 0.:
            raise ValueError(f"{tendon.name}: tendon requires structural DOFs and finite nonnegative reference mobility")
        if max(length, weight) > np.finfo(np.float32).max:
            raise ValueError(f"{tendon.name}: reference data exceed the float32 range")
        rows.append((tendon.kind, path, columns, length, weight, tendon.limits,
                     tendon.margin, tendon.solref, tendon.solimp, tendon.stiffness, tendon.damping,
                     tendon.friction, tendon.springlength, tendon.friction_ref, tendon.friction_imp,
                     tendon.stiffnesspoly, tendon.dampingpoly, tendon.armature,
                     float(np.linalg.norm(acceleration))))
    return tuple(rows)


def _segment(first, last, jacobian):
    segment = last[1] - first[1]
    distance = np.linalg.norm(segment)
    # Match the spatial-tendon runtime at a coincident pair (MuJoCo mjMINVAL).
    direction = np.array((1., 0., 0.)) if distance < 1e-15 else segment / distance
    return distance, direction @ (jacobian(*last) - jacobian(*first))
