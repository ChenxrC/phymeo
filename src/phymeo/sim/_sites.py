"""Registered attachment frames and instantaneous point kinematics in world space."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from ..builders._robot_asset import RobotAsset
from ..dynamics.robot_kinematics import _point_jacobians_at, forward_kinematics
from ..dynamics.rotation import matrix_quaternion, quaternion_matrix
from ._model import (
    AssetHandle,
    BuilderIdentity,
    SourceHandle,
    _integer,
    _name,
    _orientation,
    _vector,
)
from ._rigid import RigidBody, mass_properties


def _rot(q):
    return quaternion_matrix(np.asarray(q)[None])[0]


@dataclass(frozen=True, slots=True, eq=False)
class Site:
    """Builder-owned, massless frame. Coordinates are local to the authored link."""

    builder_id: BuilderIdentity
    world: int
    index: int
    name: str
    body: SourceHandle | None
    position: tuple
    rotation_xyzw: tuple

    @property
    def signature(self):
        owner = None if self.body is None else (self.body.asset.index, self.body.source_name)
        return self.world, self.name, owner, self.position, self.rotation_xyzw


def register_site(builder, body, position, rotation_xyzw, name, world):
    if isinstance(body, AssetHandle):
        if body not in builder._body_drafts and not isinstance(builder._placed(body).row.record.asset, RigidBody):
            raise ValueError("select a robot link with builder.lookup(asset, 'link', name)")
        body = builder.lookup(body, "link", "body")
    if body is not None:
        if type(body) is not SourceHandle or body.kind != "link":
            raise TypeError("site requires a link, a rigid body or body=None for world")
        if builder.lookup(body.asset, "link", body.source_name) != body:
            raise ValueError("foreign site link")
        if world is None:
            world = body.world_key
    key = builder.world_key if world is None else _integer(world, "site world")
    if key not in builder.world_keys or (body is not None and body.world_key != key):
        raise ValueError("site world does not match its owner")
    index = len(builder._sites)
    name = f"site-{index}" if name is None else _name(name, "site name")
    if any(s.name == name and s.world == key for s in builder._sites):
        raise ValueError("duplicate site name in world")
    q = _vector(rotation_xyzw, 4, "site rotation")
    if abs(np.hypot.reduce(q) - 1) > 1e-6:
        raise ValueError("site rotation must be a unit xyzw quaternion")
    site = Site(builder._identity, key, index, name, body, tuple(map(float, _vector(position, 3, "site position"))),
                tuple(map(float, _orientation(q, "site rotation"))))
    builder._sites.append(site)
    return site


@dataclass(frozen=True, slots=True)
class _Binding:
    row: object
    link: int | None
    position: tuple
    orientation: tuple
    q: slice
    v: slice
    com: tuple | None = None

    @property
    def owner(self):
        if self.link is None:
            return None
        return self.row.handle, self.link


def bind_sites(scene):
    table = {}
    names = set()
    for i, site in enumerate(scene.sites):
        if (type(site) is not Site or site.index != i or site.builder_id is not scene.builder_id
                or (site.world, site.name) in names):
            raise ValueError("invalid or duplicate Site registration")
        scene.world_slot(site.world)
        names.add((site.world, site.name))
        if site.body is None:
            table[site] = _Binding(None, None, site.position, site.rotation_xyzw, slice(0), slice(0))
            continue
        ref = site.body
        if ref.world_key != site.world or scene.lookup(ref.asset, "link", ref.source_name) != ref:
            raise ValueError("site link does not match the model")
        row = scene.instance(ref.asset)
        asset = row.record.asset
        point, orientation = site.position, site.rotation_xyzw
        com = None
        if isinstance(asset, RigidBody):
            link = None if asset.fixed else 0
            if not asset.fixed:
                com = tuple(mass_properties(asset).com)
        elif isinstance(asset, RobotAsset):
            if hasattr(asset, "authored_to_model_points"):
                frame = asset.sites[ref.source_name]
                link = frame.link_index
                point = tuple(asset.authored_to_model_points(ref.source_name, point))
                orientation = tuple(matrix_quaternion(_rot(frame.local_orientation_xyzw) @ _rot(orientation)))
            else:
                link = None if ref.source_name == asset.root_link else asset.link_names.index(ref.source_name)
                if link is None:
                    root = _rot(asset.root_xyzw)
                    point = tuple(np.asarray(asset.root_xyz) + root @ point)
                    orientation = tuple(matrix_quaternion(root @ _rot(orientation)))
        else:
            raise ValueError("sites currently require a fixed-base robot or a rigid body")
        table[site] = _Binding(row, link, point, orientation, scene.q_slice(ref.asset), scene.v_slice(ref.asset), com)
    return MappingProxyType(table)


@dataclass(frozen=True, slots=True)
class _Point:
    position: np.ndarray
    rotation: np.ndarray
    velocity: np.ndarray
    spin: np.ndarray
    columns: slice
    linear: np.ndarray

    def scatter(self, loads, force):
        loads[self.columns] += self.linear.T @ force


class SiteFrame:
    """One attempt's FK and site cache. Jacobian columns follow public velocity order."""

    def __init__(self, bindings, q, v):
        self.bindings = bindings
        self.q, self.v = q, v
        self._trees = {}
        self._points = {}

    def point(self, site):
        if site not in self._points:
            if site not in self.bindings:
                raise ValueError("site does not belong to this model")
            self._points[site] = self._sample(self.bindings[site])
        return self._points[site]

    def _sample(self, bound):
        row = bound.row
        local, axes = np.asarray(bound.position), _rot(bound.orientation)
        if bound.link is None:
            if row is not None:
                rotation = _rot(row.base_orientation)
                local, axes = row.base_position + rotation @ local, rotation @ axes
            return _Point(local, axes, np.zeros(3), np.zeros(3), slice(0), np.empty((3, 0)))
        q, v = self.q[bound.q], self.v[bound.v]
        if bound.com is not None:
            rotation = _rot(q[3:])
            pos = q[:3] + rotation @ local
            # V stores COM velocity and world angular velocity, Q stores the body origin.
            arm = rotation @ (local - bound.com)
            linear = np.column_stack((np.eye(3), np.cross(np.eye(3), arm).T))
            return _Point(pos, rotation @ axes, linear @ v, v[3:], bound.v, linear)
        if row.handle not in self._trees:
            tree = row.record.asset.model
            self._trees[row.handle] = tree, forward_kinematics(tree, q), _rot(row.base_orientation)
        tree, fk, base = self._trees[row.handle]
        i = bound.link
        pos = row.base_position + base @ (fk.position[i] + fk.rotation[i] @ local)
        linear, angular = _point_jacobians_at(tree, fk, [i], [local])
        jac = base @ linear[0]
        return _Point(pos, base @ fk.rotation[i] @ axes, jac @ v, base @ angular[0] @ v, bound.v, jac)


def _confirmed(model, frame, site):
    if frame.model_id != model.model_id or not frame.stamps:
        raise ValueError("site observations require a confirmed frame from this model")
    return SiteFrame(model._site_bindings, frame.joint_q, frame.joint_qd).point(site)


def site_pose(model, frame, site):
    """World xyz and active site-to-world XYZW rotation at a confirmed frame."""
    p = _confirmed(model, frame, site)
    return tuple(p.position), tuple(matrix_quaternion(p.rotation))


def site_velocity(model, frame, site):
    """World linear velocity at the site and world angular velocity."""
    p = _confirmed(model, frame, site)
    return tuple(p.velocity), tuple(p.spin)
