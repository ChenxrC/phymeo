"""Pack authored convex mesh data into the bounded Host model descriptors."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Mesh:
    vertices: object
    triangles: object
    polygons: tuple
    normals: tuple


def mesh_fields(meshes):
    fields = dict(mesh_vertadr=[], mesh_vertnum=[], mesh_faceadr=[], mesh_vert=[],
                  mesh_face=[], mesh_polyadr=[], mesh_polynum=[], mesh_polynormal=[],
                  mesh_polyvertadr=[], mesh_polyvertnum=[], mesh_polyvert=[],
                  mesh_polymapadr=[], mesh_polymapnum=[], mesh_polymap=[])
    for mesh in meshes:
        vertices, triangles = mesh.vertices, mesh.triangles
        fields["mesh_vertadr"].append(len(fields["mesh_vert"]))
        fields["mesh_vertnum"].append(len(vertices))
        fields["mesh_faceadr"].append(len(fields["mesh_face"]))
        fields["mesh_vert"].extend(vertices)
        fields["mesh_face"].extend(triangles)
        fields["mesh_polyadr"].append(len(fields["mesh_polynormal"]))
        fields["mesh_polynum"].append(len(mesh.polygons))
        fields["mesh_polynormal"].extend(mesh.normals)
        adjacent = [[] for _ in vertices]
        for index, polygon in enumerate(mesh.polygons):
            fields["mesh_polyvertadr"].append(len(fields["mesh_polyvert"]))
            fields["mesh_polyvertnum"].append(len(polygon))
            fields["mesh_polyvert"].extend(polygon)
            for vertex in polygon:
                adjacent[vertex].append(index)
        for polygons in adjacent:
            fields["mesh_polymapadr"].append(len(fields["mesh_polymap"]))
            fields["mesh_polymapnum"].append(len(polygons))
            fields["mesh_polymap"].extend(polygons)
    count = len(meshes)
    fields.update(nmesh=count, nmeshvert=len(fields["mesh_vert"]),
                  nmeshface=len(fields["mesh_face"]), nmeshpoly=len(fields["mesh_polynormal"]),
                  nmeshpolyvert=len(fields["mesh_polyvert"]), nmeshpolymap=len(fields["mesh_polymap"]),
                  nmaxpolygon=max(fields["mesh_polyvertnum"], default=0),
                  nmaxmeshdeg=max(fields["mesh_polymapnum"], default=0),
                  mesh_graphadr=np.full(count, -1), mesh_octadr=np.full(count, -1),
                  mesh_normaladr=np.full(count, -1), mesh_quat=np.tile((1., 0., 0., 0.), (count, 1)))
    return fields
