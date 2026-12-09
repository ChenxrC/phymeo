"""Cold conversion of a compiled native template to public local ray surfaces."""

from dataclasses import dataclass

from ..geometry.ray_surface import RaySurface


@dataclass(frozen=True)
class NativeRayScene:
    compilation: object
    surfaces: tuple
    bodies: tuple
    contract_version: int = 1


def _autonomous_geometry(compilation):
    from .authored_shapes import local_shapes, visual_mesh
    from .primitive_phycore import PrimitiveCompilation

    primitive = isinstance(compilation, PrimitiveCompilation)
    statics = compilation.statics if primitive else compilation.static_shapes
    for shape in statics:
        yield (shape.name, 0, shape.kind, shape.size, shape.position,
               shape.orientation_xyzw, visual_mesh(shape))
    if not primitive:
        for name, body, kind, size, position, rotation, _, _, *mesh_id in compilation.geom_rows[len(statics):]:
            mesh = (compilation.model.meshes[mesh_id[0]].visual
                    if mesh_id and mesh_id[0] is not None else None)
            yield name, body, kind, size, position, rotation, mesh
    free_bodies = compilation.bodies if primitive else (body for body, _, _ in compilation.free_objects)
    first = 1 if primitive else compilation.free_start
    for owner, body in enumerate(free_bodies, first):
        for shape in local_shapes(body):
            yield (shape.name, owner, shape.kind, shape.size, shape.position,
                   shape.orientation_xyzw, visual_mesh(shape))


def _compile_autonomous_rays(template, bodies, shapes):
    surfaces, bindings = [], []
    for index, (name, body, kind, size, position, rotation, mesh) in enumerate(
        _autonomous_geometry(template.compilation)
    ):
        if shapes.get(index) != name or body not in bodies:
            raise ValueError("ray geometry does not match native shape and body identities")
        if mesh is None:
            vertices, triangles = (), ()
        else:
            kind, size = "mesh", ()
            vertices, triangles = mesh.vertices, mesh.triangles
        surfaces.append(RaySurface(
            name, bodies[body], kind, () if kind == "plane" else size, position, rotation,
            vertices, triangles,
        ))
        bindings.append(body)
    if len(surfaces) != len(shapes):
        raise ValueError("ray scene requires complete public shape identity")
    return NativeRayScene(template.compilation, tuple(surfaces), tuple(bindings))


def compile_ray_scene(template):
    from .primitive_phycore import PrimitiveCompilation
    from .scalar_phycore import ScalarCompilation

    bodies = {index: name for name, index in template.body_bindings}
    bodies.setdefault(0, "world")
    shapes = {index: name for name, index in template.shape_bindings}
    if isinstance(template.compilation, (PrimitiveCompilation, ScalarCompilation)):
        return _compile_autonomous_rays(template, bodies, shapes)
    return _compile_mujoco_rays(template, bodies, shapes)


def _compile_mujoco_rays(template, bodies, shapes):
    import mujoco as mj

    model = template.compilation.fresh_native_model()
    if set(shapes) != set(range(model.ngeom)):
        raise ValueError("ray scene requires complete public shape identity")
    kinds = {
        int(mj.mjtGeom.mjGEOM_PLANE): ("plane", 0),
        int(mj.mjtGeom.mjGEOM_SPHERE): ("sphere", 1),
        int(mj.mjtGeom.mjGEOM_CAPSULE): ("capsule", 2),
        int(mj.mjtGeom.mjGEOM_ELLIPSOID): ("ellipsoid", 3),
        int(mj.mjtGeom.mjGEOM_CYLINDER): ("cylinder", 2),
        int(mj.mjtGeom.mjGEOM_BOX): ("box", 3),
        int(mj.mjtGeom.mjGEOM_MESH): ("mesh", 0),
    }
    surfaces, bindings = [], []
    for i in range(model.ngeom):
        if int(model.geom_type[i]) not in kinds:
            raise NotImplementedError(f"native ray geom type {model.geom_type[i]} is unqualified")
        kind, width = kinds[int(model.geom_type[i])]
        body = int(model.geom_bodyid[i])
        if body not in bodies:
            raise ValueError("ray surface has no public body identity")
        vertices, triangles = (), ()
        if kind == "mesh":
            mesh = int(model.geom_dataid[i])
            va, vn = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            fa, fn = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
            vertices = tuple(map(tuple, model.mesh_vert[va : va + vn]))
            triangles = tuple(map(tuple, model.mesh_face[fa : fa + fn]))
        q = model.geom_quat[i]
        surfaces.append(
            RaySurface(
                shapes[i],
                bodies[body],
                kind,
                tuple(model.geom_size[i, :width]),
                tuple(model.geom_pos[i]),
                (q[1], q[2], q[3], q[0]),
                vertices,
                triangles,
            )
        )
        bindings.append(body)
    return NativeRayScene(template.compilation, tuple(surfaces), tuple(bindings))
