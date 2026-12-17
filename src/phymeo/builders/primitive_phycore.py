"""Online PHYMEO lowering for centred free primitives and static surfaces."""

import math
from dataclasses import dataclass, replace

import numpy as np

from .._joint_constraints import DEFAULT_REF
from ..constraints.collision_shapes import CollisionKey
from ..dynamics.rotation import matrix_quaternion, quaternion_matrix
from ..geometry.visual import VisualScene
from .authored_shapes import (
    NativeCompoundBody,
    local_shapes,
    shape_identity,
    visual_instance,
    visual_mesh,
)
from .collision_sources import (
    CollisionSourceMapping,
    SourceGeometry,
    _digest,
    native_exclusion_arguments,
)
from .native_assembly import NativeRigidShape, NativeStaticShape, NativeTemplate
from .native_frames import NativeFrameMetadata
from .phycore_gravity import compile_world_gravity
from .phycore_options import compile_solver_options, resolve_jacobian


def _wxyz(q):
    return q[3], q[0], q[1], q[2]


def _cylinder_mass_properties(radius, half_height):
    """Volume and principal moments per unit mass for a solid Z-axis cylinder."""
    volume = 2 * np.pi * radius ** 2 * half_height
    transverse = radius ** 2 / 4 + half_height ** 2 / 3
    return volume, np.array((transverse, transverse, radius ** 2 / 2))


def _mass_and_inertia(shape):
    """Resolve the authored mass/density and principal moments in SI."""
    if isinstance(shape, NativeCompoundBody):
        return shape.mass, shape.inertia
    if shape.kind == "sphere":
        radius = shape.size[0]
        volume = 4 / 3 * np.pi * radius ** 3
        per_mass = np.full(3, .4 * radius ** 2)
    elif shape.kind == "box":
        half = np.asarray(shape.size)
        volume = 8 * np.prod(half)
        per_mass = (np.roll(half, 1) ** 2 + np.roll(half, -1) ** 2) / 3
    elif shape.kind == "cylinder":
        volume, per_mass = _cylinder_mass_properties(*shape.size)
    elif shape.kind == "ellipsoid":
        radii = np.asarray(shape.size)
        volume = 4 * np.pi / 3 * np.prod(radii)
        per_mass = (np.roll(radii, 1) ** 2 + np.roll(radii, -1) ** 2) / 5
    elif shape.kind == "capsule":
        radius, half_height = shape.size
        barrel, barrel_moments = _cylinder_mass_properties(radius, half_height)
        caps = 4 * np.pi / 3 * radius ** 3
        # Each hemisphere COM is 3r/8 from its equatorial plane.
        polar = .4 * radius ** 2
        transverse = polar + half_height ** 2 + .75 * half_height * radius
        volume = barrel + caps
        per_mass = (barrel * barrel_moments + caps * np.array((transverse, transverse, polar))) / volume
    else:
        raise NotImplementedError(f"primitive PhyCore does not support dynamic {shape.kind}")
    if shape.axial_direction == "y":
        per_mass = per_mass[[0, 2, 1]]
    mass = shape.mass if shape.mass is not None else shape.density * volume
    inertia = per_mass * mass
    with np.errstate(over="ignore", divide="ignore", under="ignore"):
        exported = np.asarray([mass, *inertia, 1 / mass, *(1 / inertia)], np.float32)
    if not np.isfinite(exported).all() or not (exported > 0.).all():
        raise ValueError("primitive mass, inertia and inverse values require finite positive FP32")
    return float(mass), tuple(map(float, inertia))


def _free_body_input(frontend, shape, mass, inertia, meshes):
    if isinstance(shape, NativeCompoundBody):
        if getattr(frontend, "COMPOUND_FREE_BODY_CONTRACT", None) != 1:
            raise ValueError("PhyCore compound free body input contract v1 is required")
        parts = tuple(_geometry_input(frontend, part, meshes) for part in shape.shapes)
        # The first argument continues to carry the body's initial pose.
        root = replace(parts[0], position=shape.position, rotation=_wxyz(shape.orientation_xyzw))
        return frontend.FreeBody(root, mass, inertia, local_shapes=parts, com=shape.com,
                                 inertia_rotation=_wxyz(shape.inertia_rotation_xyzw))
    geometry = frontend.Geometry(
        shape.kind, shape.size, shape.position, _wxyz(shape.orientation_xyzw),
        shape.friction, shape.contact_dim,
    )
    if shape.axial_direction == "z":
        return frontend.FreeBody(geometry, mass, inertia)
    if getattr(frontend, "FREE_GEOM_ROTATION_INPUT_CONTRACT", None) != 1:
        raise ValueError("PhyCore free geometry rotation input contract v1 is required")
    return frontend.FreeBody(
        geometry, mass, inertia, geom_rotation=_wxyz(shape.geom_orientation_xyzw),
    )


def _convex_mesh_input(compiled, meshes):
    from .._multibody._native_mesh import Mesh

    key = id(compiled)
    if key not in meshes:
        meshes[key] = Mesh(compiled.visual.vertices, compiled.visual.triangles, compiled.polygons, compiled.normals)
    return meshes[key]


def _geometry_input(frontend, shape, meshes):
    kwargs = {}
    kind = shape.kind
    if kind == "heightfield":
        if getattr(frontend, "HEIGHTFIELD_INPUT_CONTRACT", None) != 1:
            raise ValueError("PhyCore heightfield input contract v1 is required")
        kwargs["heightfield"] = shape.heightfield
        kwargs["heightfield_base"] = shape.heightfield_base
    elif kind == "triangle_mesh":
        if getattr(frontend, "TRIANGLE_SURFACE_INPUT_CONTRACT", None) != 1:
            raise ValueError("PhyCore triangle surface input contract v1 is required")
        kind = "mesh"
        key = id(shape.mesh)
        if key not in meshes:
            meshes[key] = frontend.TriangleMesh(shape.mesh.vertices, shape.mesh.triangles)
        kwargs["mesh"] = meshes[key]
    elif shape.mesh is not None:
        kwargs["mesh"] = _convex_mesh_input(shape.mesh, meshes)
    return frontend.Geometry(kind, shape.size, shape.position, _wxyz(shape.orientation_xyzw),
                             shape.friction, shape.contact_dim, **kwargs)


def native_contact_arguments(frontend, rows, pairs):
    if not rows and not pairs:
        return {}
    if getattr(frontend, "GEOM_CONTACT_INPUT_CONTRACT", None) != 2:
        raise ValueError("PhyCore geometry contact input contract v2 is required")
    return {"geom_contacts": rows, "contact_pairs": pairs}


def native_contact_parameters(properties):
    """Resolve authored frictionless and nominal restitution inputs for PhyCore."""
    parameters = dict(properties)
    if parameters.get("mu") == 0. and not (
        parameters.get("mu_torsional", 0.) or parameters.get("mu_rolling", 0.)
    ):
        # The pyramidal rows are ill-conditioned when sliding friction is
        # zero. Use the physical normal-only constraint for implicit condim.
        parameters.setdefault("condim", 1)
    coefficient = parameters.pop("restitution", 0.)
    if not 0. <= coefficient <= 1.:
        raise ValueError("restitution must be between zero and one")
    if coefficient > 0.:
        if "solref" in parameters:
            raise ValueError("restitution and explicit solref cannot be set on the same shape")
        # Retain the default 20 ms critically damped contact stiffness.
        # Change only damping using the underdamped oscillator's log decrement.
        time_constant = DEFAULT_REF[0]
        decay = -math.log(coefficient)
        ratio = decay / math.hypot(math.pi, decay)
        parameters["solref"] = (-1. / time_constant ** 2, -2. * ratio / time_constant)
    return parameters


@dataclass(frozen=True)
class PrimitiveCompilation:
    """Immutable solvers inputs derived from Stage, including world-local identities."""

    bodies: tuple[NativeRigidShape, ...]
    statics: tuple[NativeStaticShape, ...]
    mass: tuple
    principal_inertia: tuple
    timestep: float
    gravity: tuple
    integrator: str
    collision_source: CollisionSourceMapping
    weld_names: tuple[str, ...] = ()
    weld_rows: tuple = ()
    excluded_geom_pairs: tuple = ()
    solver_options: tuple = ()
    world_gravity: tuple = ()
    connect_names: tuple = ()
    connect_rows: tuple = ()
    geom_contacts: tuple = ()
    contact_pairs: tuple = ()

    @property
    def free_bindings(self):
        return tuple((body.name, i + 1, i * 7, i * 6, getattr(body, "com", (0., 0., 0.)))
                     for i, body in enumerate(self.bodies))

    def upload_model(self, frontend):
        """Send compiled mass properties and shape options to the native frontend."""
        kinds = {shape.kind for shape in self.statics}
        kinds.update(shape.kind for body in self.bodies for shape in local_shapes(body))
        if (getattr(frontend, "CYLINDER_INPUT_CONTRACT", None) != 1 and "cylinder" in kinds):
            raise ValueError("PhyCore cylinder input contract v1 is required")
        require_rounded_primitives(frontend, kinds)

        meshes = {}
        return frontend.put_primitive_model(
            tuple(_free_body_input(frontend, shape, mass, inertia, meshes)
                  for shape, mass, inertia in zip(self.bodies, self.mass, self.principal_inertia)),
            tuple(_geometry_input(frontend, shape, meshes) for shape in self.statics), timestep=self.timestep,
            gravity=self.gravity, integrator=self.integrator,
            **body_equality_arguments(frontend, self.weld_rows, self.connect_rows),
            **native_contact_arguments(frontend, self.geom_contacts, self.contact_pairs),
            **native_exclusion_arguments(frontend, self.excluded_geom_pairs),
        )

    def initial_coordinates(self):
        q = tuple(value for body in self.bodies for value in
                  (*body.position, body.orientation_xyzw[3], *body.orientation_xyzw[:3]))
        return q, (0.,) * (6 * len(self.bodies))

    def create_initial_bank(self, frontend, model, **capacity):
        """Seed authored pose plus static frames; the Host computes derived observations."""
        qpos, _ = self.initial_coordinates()
        static_q = np.asarray([shape.orientation_xyzw for shape in self.statics]).reshape(-1, 4)
        return frontend.make_primitive_data(
            model, qpos, tuple(shape.position for shape in self.statics),
            quaternion_matrix(static_q), **capacity,
        )


def require_rounded_primitives(frontend, kinds):
    if (getattr(frontend, "ROUNDED_PRIMITIVE_INPUT_CONTRACT", None) != 1
            and any(kind in ("capsule", "ellipsoid") for kind in kinds)):
        raise ValueError("PhyCore capsule and ellipsoid input contract v1 is required")


@dataclass(frozen=True)
class NativeBodyWeld:
    """A body equality with an anchor expressed in body2's frame.

    None denotes world. The target expresses body2 relative to body1 and
    defaults to the authored rest transform. Units are metres and XYZW.
    """

    name: str
    body1: str | None
    body2: str | None
    anchor: tuple = (0., 0., 0.)
    relative_pose: tuple | None = None
    torque_scale: float = 1.
    enabled: bool = True
    solref: tuple | None = None
    solimp: tuple | None = None
    allow_zero_torque: bool = False


def _compile_welds(welds, rest):
    seen = set()
    names, rows = [], []
    for weld in welds:
        if not isinstance(weld, NativeBodyWeld):
            raise TypeError("welds require NativeBodyWeld inputs")
        if not weld.name or weld.name in seen:
            raise ValueError("welds require unique nonempty names")
        if weld.body1 not in rest or weld.body2 not in rest or weld.body1 == weld.body2:
            raise ValueError(f"weld {weld.name!r} requires distinct scene bodies or world")
        p1, r1, a = rest[weld.body1]
        p2, r2, b = rest[weld.body2]
        anchor = np.asarray(weld.anchor, dtype=np.float64)
        scale = float(weld.torque_scale)
        if (anchor.shape != (3,) or not np.isfinite(anchor).all() or not np.isfinite(scale)
                or scale < 0 or scale == 0 and not weld.allow_zero_torque):
            raise ValueError("weld requires a finite anchor and positive finite torque scale")
        if type(weld.enabled) is not bool:
            raise ValueError("weld enabled must be boolean")
        if weld.relative_pose is None:
            rotation = r1.T @ r2
            delta = r1.T @ (p2 - p1)
            quat = matrix_quaternion(rotation)
        else:
            delta, quat = [np.asarray(value, dtype=np.float64) for value in weld.relative_pose]
            if (delta.shape != (3,) or quat.shape != (4,)
                    or not np.isfinite(delta).all() or not np.isfinite(quat).all()
                    or np.linalg.norm(quat) == 0):
                raise ValueError("weld relative pose requires a finite translation and nonzero XYZW quaternion")
            quat = quat / np.linalg.norm(quat)
            rotation = quaternion_matrix(quat[None])[0]
        local1 = delta + rotation @ anchor
        names.append(weld.name)
        seen.add(weld.name)
        rows.append((a, b, (*anchor, *local1, *_wxyz(quat), scale), weld.enabled,
                     False, weld.solref, weld.solimp))
    return tuple(names), tuple(rows)


@dataclass(frozen=True)
class NativeBodyConnect:
    """Connect two points in the authored rest pose. Anchor is local to body1."""

    name: str
    body1: str | None
    body2: str | None
    anchor: tuple = (0., 0., 0.)
    enabled: bool = True
    solref: tuple | None = None
    solimp: tuple | None = None


def _compile_connects(connects, rest, existing_names):
    seen = set(existing_names)
    names, rows = [], []
    for connect in connects:
        if not isinstance(connect, NativeBodyConnect):
            raise TypeError("connects require NativeBodyConnect inputs")
        if not connect.name or connect.name in seen:
            raise ValueError("connects require unique nonempty names")
        if connect.body1 not in rest or connect.body2 not in rest or connect.body1 == connect.body2:
            raise ValueError(f"connect {connect.name!r} requires distinct scene bodies or world")
        anchor = np.asarray(connect.anchor, dtype=np.float64)
        if anchor.shape != (3,) or not np.isfinite(anchor).all() or type(connect.enabled) is not bool:
            raise ValueError("connect requires a finite anchor and boolean enabled")
        p1, r1, i1 = rest[connect.body1]
        p2, r2, i2 = rest[connect.body2]
        anchor2 = r2.T @ (p1 + r1 @ anchor - p2)
        names.append(connect.name)
        seen.add(connect.name)
        rows.append((i1, i2, (*anchor, *anchor2, 0., 0., 0., 0., 0.), connect.enabled,
                     False, connect.solref, connect.solimp))
    return tuple(names), tuple(rows)


def body_equality_arguments(frontend, welds, connects):
    arguments = {}
    if welds:
        if getattr(frontend, "BODY_WELD_INPUT_CONTRACT", None) != 1:
            raise ValueError("PhyCore body weld input contract v1 is required")
        arguments["welds"] = welds
    if connects:
        if getattr(frontend, "BODY_CONNECT_INPUT_CONTRACT", None) != 1:
            raise ValueError("PhyCore body connect input contract v1 is required")
        arguments["connects"] = connects
    if arguments and getattr(frontend, "EXTENDED_EQUALITY_INPUT_CONTRACT", None) != 1:
        if any(row[4] or row[5] is not None or row[6] is not None for row in (*welds, *connects)):
            raise ValueError("PhyCore extended equality input contract v1 is required")
        arguments = {key: tuple(row[:4] for row in rows) for key, rows in arguments.items()}
    return arguments


def _compile_body_equalities(welds, connects, rest):
    weld_names, weld_rows = _compile_welds(welds, rest)
    connect_names, connect_rows = _compile_connects(connects, rest, weld_names)
    return dict(weld_names=weld_names, weld_rows=weld_rows,
                connect_names=connect_names, connect_rows=connect_rows)


def compile_phymeo_native(*, timestep, gravity, static_shapes, rigid_shapes,
                          integrator, capture_visuals=False, capture_frames=False, assets=(), welds=(),
                          solver_options=None, world_gravity=None, connects=(), joint_equalities=(),
                          stage_joints=(), cpu=False):
    """Compile PHYMEO scene inputs into a homogeneous PhyCore template."""
    statics, bodies, assets = tuple(static_shapes), tuple(rigid_shapes), tuple(assets)
    if stage_joints:
        from .stage_joint_phycore import order_stage_bodies

        bodies = order_stage_bodies(bodies, stage_joints)
    native_options = compile_solver_options(solver_options)
    gravity_rows = compile_world_gravity(world_gravity)
    if not isinstance(integrator, str) or integrator not in ("euler", "rk4", "implicitfast"):
        raise ValueError("autonomous PhyCore integrator requires euler, rk4 or implicitfast")
    if integrator == "implicitfast" and any(
        name in ("density", "viscosity") and np.any(value) for name, value in native_options
    ):
        raise NotImplementedError("PhyCore implicitfast with a fluid medium is unavailable")
    if not np.isfinite(timestep) or timestep <= 0:
        raise ValueError("primitive timestep requires a positive finite value")
    if len(gravity) != 3 or not np.isfinite(gravity).all():
        raise ValueError("primitive gravity requires three finite components")
    sources = ()
    if assets:
        from .scalar_phycore import read_articulation_source

        sources = tuple(read_articulation_source(asset) for asset in assets)
    if assets or stage_joints:
        from ._mjcf_contact import bind_mjcf_contacts
        from .mjcf_tree_phycore import compile_joint_tree_scene, uses_mjcf_joint_tree

        multiple_free_roots = sum(asset.floating for asset in assets) > 1
        if stage_joints or multiple_free_roots or any(
            uses_mjcf_joint_tree(xml) or (xml.tag == "robot" and any(
                joint.get("type") in {"planar", "floating"} for joint in xml.findall("joint")
            ))
            for _, xml in sources
        ) or any(asset.joint_coordinates for asset in assets):
            template = compile_joint_tree_scene(
                assets, sources, statics=statics, authored_bodies=bodies, stage_joints=stage_joints,
                timestep=timestep, gravity=gravity, integrator=integrator,
                capture_visuals=capture_visuals, capture_frames=capture_frames,
                solver_options=native_options, world_gravity=gravity_rows,
                welds=welds, connects=connects, joint_equalities=joint_equalities, cpu=cpu,
            )

            return bind_mjcf_contacts(template, assets, sources)

        from .scalar_phycore import compile_scalar_scene

        template = compile_scalar_scene(
            assets, timestep=timestep, gravity=gravity, statics=statics, integrator=integrator,
            capture_visuals=capture_visuals, capture_frames=capture_frames, free_objects=bodies,
            sources=sources, cpu=cpu,
        )
        compiled = template.compilation
        nv = sum(nv for _, nv in template.joint_dimensions)
        native_options = resolve_jacobian(native_options, nv, cpu=cpu)
        constraints = compiled.bind_equalities(template.body_bindings, welds, connects, joint_equalities)
        template = replace(template, compilation=replace(
            compiled, solver_options=native_options, world_gravity=gravity_rows, **constraints
        ))
        return bind_mjcf_contacts(template, assets, sources)
    if joint_equalities:
        raise ValueError("PhyCore scalar joint equalities require an articulated model")
    return build_primitive_template(
        bodies, statics, timestep=timestep, gravity=gravity, integrator=integrator,
        capture_visuals=capture_visuals, capture_frames=capture_frames,
        native_options=resolve_jacobian(native_options, 6 * len(bodies), cpu=cpu),
        gravity_rows=gravity_rows, welds=welds, connects=connects,
    )


def build_primitive_template(bodies, statics, *, timestep, gravity, integrator, capture_visuals,
                             capture_frames, native_options, gravity_rows, welds=(), connects=()):
    """Bind shared geometry, inertia and visuals in native body order."""
    owned = [(0, None, shape, i) for i, shape in enumerate(statics)]
    owned.extend((body_index, body.name, shape, shape_index)
                 for body_index, body in enumerate(bodies, 1)
                 for shape_index, shape in enumerate(local_shapes(body)))
    names = [shape.name for _, _, shape, _ in owned]
    if len(set(names)) != len(names) or len({body.name for body in bodies}) != len(bodies):
        raise ValueError("duplicate primitive identity")

    physical = tuple(map(_mass_and_inertia, bodies))
    source_rows = tuple(
        SourceGeometry(CollisionKey(0, body, index), i, name, shape.name, body)
        for i, (body, name, shape, index) in enumerate(owned)
    )
    identity = _digest(("phymeo-primitive-v1", tuple(repr(body) for body in bodies),
                        tuple(shape_identity(shape) for _, _, shape, _ in owned)))
    sources = CollisionSourceMapping(identity, "stage", 0, source_rows, ())
    body_equalities = {}
    if welds or connects:
        rest = {None: (np.zeros(3), np.eye(3), 0)}
        for index, body in enumerate(bodies, 1):
            matrix = quaternion_matrix(np.asarray([body.orientation_xyzw]))[0]
            rest[body.name] = np.asarray(body.position), matrix, index
        body_equalities = _compile_body_equalities(welds, connects, rest)
    compilation = PrimitiveCompilation(
        bodies, statics, tuple(row[0] for row in physical), tuple(row[1] for row in physical),
        float(timestep), tuple(map(float, gravity)), integrator, sources,
        solver_options=native_options,
        world_gravity=gravity_rows,
        **body_equalities,
    )
    frames = NativeFrameMetadata(tuple((body.name, getattr(body, "com", (0., 0., 0.)))
                                       for body in bodies), ())
    visual = None
    if capture_visuals:
        entries = tuple(visual_instance(shape, name) for _, name, shape, _ in owned if shape.visible)
        meshes = tuple(visual_mesh(shape) for _, _, shape, _ in owned
                       if shape.mesh is not None and shape.visible)
        visual = VisualScene(entries, meshes)
    return NativeTemplate(
        compilation=compilation, initial_state=None,
        joint_bindings=tuple((body.name + "::free", i, i * 7, i * 6, None)
                             for i, body in enumerate(bodies)),
        joint_dimensions=((7, 6),) * len(bodies),
        body_bindings=tuple((body.name, i + 1) for i, body in enumerate(bodies)),
        shape_bindings=tuple((name, i) for i, name in enumerate(names)),
        asset_sources=(), qualification=f"native primitive PhyCore {integrator}",
        frame_metadata=frames if capture_frames else None, visual_scene=visual,
    )
