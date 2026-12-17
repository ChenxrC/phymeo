# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shape conversion for callers explicitly supplying a Newton model."""

import newton
import numpy as np

from ._compute import wp


def _merge_meshes(
    points: list[np.array] = (),
    indices: list[np.array] = (),
    shape_ids: np.array = (),
    material_ids: np.array = (),
) -> tuple[wp.array, wp.array, wp.array, np.array]:
    """Merges the points and indices of several meshes into a single one"""

    pt_count = np.array([len(pts) for pts in points])
    face_count = np.array([len(idx) // 3 for idx in indices])
    offsets = np.cumsum(pt_count) - pt_count

    merged_points = np.vstack([pts[:, :3] for pts in points])
    merged_indices = np.concatenate([idx + offsets[k] for k, idx in enumerate(indices)])
    vertex_shape_ids = np.repeat(np.arange(len(points), dtype=int), repeats=pt_count)
    face_shape_ids = np.repeat(np.arange(len(points), dtype=int), repeats=face_count)

    return (
        wp.array(merged_points, dtype=wp.vec3),
        wp.array(merged_indices, dtype=int),
        wp.array(shape_ids[vertex_shape_ids], dtype=int),
        np.array(material_ids, dtype=int)[face_shape_ids],
    )


def _get_shape_mesh(model: newton.Model, shape_id: int, geo_type: newton.GeoType, geo_scale: wp.vec3) -> newton.Mesh:
    """Get a shape mesh from a model."""

    if geo_type == newton.GeoType.MESH:
        src_mesh = model.shape_source[shape_id]
        vertices = src_mesh.vertices * np.array(geo_scale)
        indices = src_mesh.indices
        return newton.Mesh(vertices, indices, compute_inertia=False)
    if geo_type == newton.GeoType.PLANE:
        # Handle "infinite" planes encoded with non-positive scales
        width = geo_scale[0] if len(geo_scale) > 0 and geo_scale[0] > 0.0 else 1000.0
        length = geo_scale[1] if len(geo_scale) > 1 and geo_scale[1] > 0.0 else 1000.0
        mesh = newton.Mesh.create_plane(
            width,
            length,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        return mesh
    elif geo_type == newton.GeoType.SPHERE:
        radius = geo_scale[0]
        mesh = newton.Mesh.create_sphere(
            radius,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        return mesh

    elif geo_type == newton.GeoType.CAPSULE:
        radius, half_height = geo_scale[:2]
        mesh = newton.Mesh.create_capsule(
            radius,
            half_height,
            up_axis=newton.Axis.Z,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        return mesh

    elif geo_type == newton.GeoType.CYLINDER:
        radius, half_height = geo_scale[:2]
        mesh = newton.Mesh.create_cylinder(
            radius,
            half_height,
            up_axis=newton.Axis.Z,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        return mesh

    elif geo_type == newton.GeoType.CONE:
        radius, half_height = geo_scale[:2]
        mesh = newton.Mesh.create_cone(
            radius,
            half_height,
            up_axis=newton.Axis.Z,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        return mesh

    elif geo_type == newton.GeoType.BOX:
        if len(geo_scale) == 1:
            ext = (geo_scale[0],) * 3
        else:
            ext = tuple(geo_scale[:3])
        mesh = newton.Mesh.create_box(
            ext[0],
            ext[1],
            ext[2],
            duplicate_vertices=False,
            compute_normals=False,
            compute_uvs=False,
            compute_inertia=False,
        )
        return mesh

    raise NotImplementedError(f"Shape type {geo_type} not supported")


@wp.kernel
def _apply_shape_transforms(
    points: wp.array[wp.vec3], shape_ids: wp.array[int], shape_transforms: wp.array[wp.transform]
):
    v = wp.tid()
    p = points[v]
    shape_id = shape_ids[v]
    shape_transform = shape_transforms[shape_id]
    p = wp.transform_point(shape_transform, p)
    points[v] = p


def _get_body_collision_shapes(model: newton.Model, body_index: int):
    """Returns the ids of the shapes of a body with active collision flags."""

    shape_flags = model.shape_flags.numpy()
    body_shape_ids = np.array(model.body_shapes[body_index], dtype=int)

    return body_shape_ids[(shape_flags[body_shape_ids] & newton.ShapeFlags.COLLIDE_PARTICLES) > 0]


def _get_shape_collision_materials(model: newton.Model, shape_ids: list[int]):
    """Returns the collision materials from the model for a list of shapes"""
    thicknesses = model.shape_margin.numpy()[shape_ids]
    friction = model.shape_material_mu.numpy()[shape_ids]

    return thicknesses, friction


def _create_body_collider_mesh(
    model: newton.Model,
    shape_ids: list[int],
    material_ids: list[int],
):
    """Create a collider mesh from a body."""

    shape_scale = model.shape_scale.numpy()
    shape_type = model.shape_type.numpy()

    shape_meshes = [_get_shape_mesh(model, sid, newton.GeoType(shape_type[sid]), shape_scale[sid]) for sid in shape_ids]

    collider_points, collider_indices, vertex_shape_ids, face_material_ids = _merge_meshes(
        points=[mesh.vertices for mesh in shape_meshes],
        indices=[mesh.indices for mesh in shape_meshes],
        shape_ids=shape_ids,
        material_ids=material_ids,
    )

    wp.launch(
        _apply_shape_transforms,
        dim=collider_points.shape[0],
        inputs=[
            collider_points,
            vertex_shape_ids,
            model.shape_transform,
        ],
    )

    return wp.Mesh(collider_points, collider_indices, wp.zeros_like(collider_points)), face_material_ids
