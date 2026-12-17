"""Infer MJCF body-frame mass properties from the compiler's selected geoms."""

import numpy as np

from ..dynamics.rotation import matrix_quaternion, quaternion_matrix
from ._phycore_stl import solid_mass_properties
from ._robot_xml import _numbers
from ._urdf_fixed import _principal
from .authored_shapes import _part_mass_properties


def infer_geom_inertia(name, parts, *, group_range=(0, 5)):
    """Return mass, body-frame COM, principal moments and body-relative XYZW frame."""
    components = []
    for geom, shape in parts:
        group = int(geom.get("group", "0"))
        if not group_range[0] <= group <= group_range[1] or shape.kind == "plane":
            continue
        density = float(_numbers(geom, "density", 1, shape.name, (1000.,))[0])
        mass = float(_numbers(geom, "mass", 1, shape.name)[0]) if "mass" in geom.attrib else None
        if density < 0 or (mass is not None and mass < 0):
            raise ValueError(f"{shape.name}: geom density and mass must be nonnegative")
        if mass == 0 or (mass is None and density == 0):
            continue
        if shape.mesh is None:
            volume, center, tensor = _part_mass_properties(shape)
        else:
            volume, center, tensor = solid_mass_properties(shape.mesh.visual, 1., legacy=True)
        if mass is None:
            mass = density * volume
        rotation = quaternion_matrix(np.asarray([shape.orientation_xyzw]))[0]
        components.append((mass, shape.position + rotation @ center,
                           (mass / volume) * (rotation @ tensor @ rotation.T)))
    if not components:
        return 0., (0., 0., 0.), (0., 0., 0.), (0., 0., 0., 1.)
    axes, (mass, local_com, moments) = _principal(components, name)
    return mass, tuple(axes @ local_com), tuple(moments), tuple(matrix_quaternion(axes))
