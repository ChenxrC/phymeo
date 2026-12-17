"""Dense frozen-Host layout for independent free primitives and static geometry."""

from dataclasses import dataclass, fields, replace

import numpy as np
from tyx.compat import warp as wp

from .._joint_constraints import (
    DEFAULT_IMP,
    DEFAULT_REF,
    JointConstraint,
    compile_constraints,
    tree_constraints,
)
from ._arrays import _create_array, _is_array_spec
from ._native_mesh import mesh_fields
from ._src import types
from ._triangle_surfaces import TriangleMesh, prepare_surface_inputs

COMPOUND_FREE_BODY_CONTRACT = 1
TRIANGLE_SURFACE_INPUT_CONTRACT = 1


PRIMITIVE_INPUT_CONTRACT = 1
SCALAR_INPUT_CONTRACT = 4
IMPLICITFAST_INPUT_CONTRACT = 1
MIXED_INPUT_CONTRACT = 1
STL_INPUT_CONTRACT = 1
FIXED_BODY_INPUT_CONTRACT = 1
STATIC_GEOM_INPUT_CONTRACT = 1
CYLINDER_INPUT_CONTRACT = 1
CPU_TRIANGLE_SURFACE_INPUT_CONTRACT = 1
BODY_WELD_INPUT_CONTRACT = 1
ROUNDED_PRIMITIVE_INPUT_CONTRACT = 1
FREE_GEOM_ROTATION_INPUT_CONTRACT = 1
FLOATING_FIXED_INPUT_CONTRACT = 1
CONTINUOUS_INPUT_CONTRACT = 1
COLLISION_EXCLUSION_INPUT_CONTRACT = 1
GEOM_CONTACT_INPUT_CONTRACT = 2
COLLISION_GROUP_INPUT_CONTRACT = 1
MIXED_ROOT_INPUT_CONTRACT = 1
HEIGHTFIELD_INPUT_CONTRACT = 1
BODY_CONNECT_INPUT_CONTRACT = 1
ARTICULATED_BODY_EQUALITY_INPUT_CONTRACT = 1
JOINT_EQUALITY_INPUT_CONTRACT = 1
EXTENDED_EQUALITY_INPUT_CONTRACT = 1
_IDENTITY = (1.0, 0.0, 0.0, 0.0)
_SOLREF, _SOLIMP = DEFAULT_REF, DEFAULT_IMP

_TYPES = {"sphere": types.GeomType.SPHERE, "box": types.GeomType.BOX,
          "cylinder": types.GeomType.CYLINDER,
          "ellipsoid": types.GeomType.ELLIPSOID, "capsule": types.GeomType.CAPSULE,
          "plane": types.GeomType.PLANE, "mesh": types.GeomType.MESH,
          "heightfield": types.GeomType.HFIELD}


@dataclass(frozen=True)
class Geometry:
    """WXYZ geom rotation. A Z-axis cylinder uses (radius, half-height)."""

    kind: str
    size: tuple
    position: tuple
    rotation: tuple
    friction: tuple
    condim: int
    mesh: object = None
    heightfield: object = None
    solref: tuple = _SOLREF
    solimp: tuple = _SOLIMP
    solmix: float = 1.
    priority: int = 0
    margin: float = 0.
    gap: float = 0.
    contype: int = 1
    conaffinity: int = 1
    heightfield_base: float = 1e-4


@dataclass(frozen=True)
class FreeBody:
    """带单一几何的自由体。geometry 保存初始 body pose，inertia 位于 body 坐标系。

    geom_rotation 是几何相对 body 的 WXYZ 单位四元数，默认同轴。
    """

    geometry: Geometry
    mass: float
    inertia: tuple
    geom_rotation: tuple = _IDENTITY
    local_shapes: tuple[Geometry, ...] = ()
    com: tuple = (0., 0., 0.)
    inertia_rotation: tuple = _IDENTITY

    def __post_init__(self):
        # 冻结局部旋转，避免调用方后续改写已准备的模型输入。
        q = np.asarray(self.geom_rotation, dtype=float)
        if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1.) > 1e-10:
            raise ValueError("free geometry rotation requires a finite unit WXYZ quaternion")
        object.__setattr__(self, "geom_rotation", tuple(q.tolist()))
        q = np.asarray(self.inertia_rotation, dtype=float)
        if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1.) > 1e-10:
            raise ValueError("free inertia rotation requires a finite unit WXYZ quaternion")
        com = np.asarray(self.com, dtype=float)
        if com.shape != (3,) or not np.isfinite(com.astype(np.float32)).all():
            raise ValueError("free COM requires three finite FP32 coordinates")
        shapes = tuple(self.local_shapes)
        if any(not isinstance(shape, Geometry) for shape in shapes):
            raise TypeError("free local shapes require Geometry records")
        object.__setattr__(self, "local_shapes", shapes)
        object.__setattr__(self, "com", tuple(com.tolist()))
        object.__setattr__(self, "inertia_rotation", tuple(q.tolist()))

    def local_geometry(self):
        """返回以 body 原点为中心的原生碰撞几何，保留独立的局部轴向。"""
        return replace(self.geometry, position=(0., 0., 0.), rotation=self.geom_rotation)

    def collision_geometries(self):
        return self.local_shapes or (self.local_geometry(),)



def _upload(cls, values, sizes):
    """Allocate typed layouts for declared fields and zero-length inactive inputs."""
    result = {}
    for field in fields(cls):
        value = values.get(field.name)
        if _is_array_spec(field.type):
            array = _create_array(value, field.type, sizes)
            result[field.name] = wp.zeros((0,), dtype=field.type.dtype) if array is None else array
        elif field.type in (int, bool):
            result[field.name] = field.type(value or 0)
        else:
            result[field.name] = value
    return cls(**result)


def _dense_dof_width(nv: int) -> int:
    """将真实自由度数 nv 按原生稠密求解器的布局向上取整。"""
    # 小模型使用四列对齐。大模型的分块 Cholesky 要求填充宽度整除 tile 大小。
    stride = 4 if nv <= 32 else types.TILE_SIZE_JTDAJ_DENSE
    return ((nv + stride - 1) // stride) * stride


def _topology(n, width=6):
    """Compute independent joint blocks and their frozen dense/sparse address maps."""
    nv = n * width
    triangle = width * (width + 1) // 2
    v = np.arange(nv, dtype=np.int32)
    i = np.arange(n, dtype=np.int32)
    block = v.reshape(n, width)
    local = np.arange(width)
    # Each joint occupies one independent chain in the packed lower triangle.
    rows, cols = np.tril_indices(width)
    csr_rows = (block[:, rows]).ravel()
    compact = (i[:, None] * triangle + local * (local + 1) // 2).ravel()
    dense_row = np.repeat(v, width)
    dense_col = np.repeat(block, width, axis=0).ravel()
    padded = _dense_dof_width(nv)
    ancestor = np.zeros((n + 1, padded), np.int32)
    ancestor[(i + 1)[:, None], block] = 1
    lower_lookup = np.full((nv, nv), -1, np.int32)
    # Packed order is diagonal followed by successively older ancestors.
    order = np.concatenate([np.arange(k, -1, -1) for k in range(width)])
    packed_cols = (i[:, None] * width + order).ravel()
    lower_lookup[csr_rows, packed_cols] = np.arange(n * triangle)
    mul_cols = np.asarray([[k, *range(k - 1, -1, -1), *range(k + 1, width)]
                           for k in range(width)])
    gather_cols = (i[:, None, None] * width + mul_cols).reshape(-1)
    gather_rows = dense_row
    mass = dict(nC=nv, M_rownnz=np.ones(nv), M_rowadr=v, M_colind=v, mapM2M=compact)
    return dict(
        nv=nv, nq=n * (7 if width == 6 else 1), njnt=n, ntree=n, nbody=n + 1, nbranch=n,
        nD=n * width**2, nM=n * triangle, nv_pad=padded,
        body_tree=(wp.array([0], dtype=int), wp.array(i + 1, dtype=int)),
        body_branches=i + 1, body_branch_start=np.arange(n + 1),
        body_isdofancestor=ancestor,
        dof_parentid=np.where(v % width == 0, -1, v - 1),
        dof_bodyid=np.repeat(i + 1, width), dof_jntid=np.repeat(i, width),
        dof_treeid=np.repeat(i, width), dof_Madr=compact,
        tree_bodynum=np.ones(n), tree_dofadr=i * width, tree_dofnum=np.full(n, width),
        jnt_bodyid=i + 1, jnt_qposadr=i * (7 if width == 6 else 1), jnt_dofadr=i * width,
        jnt_type=np.full(n, int(types.JointType.FREE)), jnt_axis=np.tile((0, 0, 1), (n, 1)),
        **mass,
        dof_tri_row=np.tril_indices(nv)[0], dof_tri_col=np.tril_indices(nv)[1],
        qM_fullm_i=csr_rows, qM_fullm_j=packed_cols, qM_fullm_elemid=lower_lookup,
        qD_fullm_i=dense_row, qD_fullm_j=dense_col,
        qM_mulm_rowadr=np.arange(nv + 1) * width, qM_mulm_col=gather_cols,
        qM_mulm_madr=lower_lookup[np.maximum(gather_rows, gather_cols),
                                  np.minimum(gather_rows, gather_cols)],
        qM_tiles=(types.TileSet(adr=wp.array(i * width, dtype=int), size=width),),
        qLD_updates=(), qLD_all_updates=[(0, 0, 0)], qLD_level_offsets=[0],
    )


def _body_fields(bodies, nstatic):
    """Initialize world/root frames and derive finite masses and inverse weights."""
    n = len(bodies)
    i = np.arange(n)
    masses = np.asarray([body.mass for body in bodies], dtype=float)
    inertia = np.asarray([body.inertia for body in bodies], dtype=float).reshape(n, 3)
    pose = np.array([(*b.geometry.position, *b.geometry.rotation) for b in bodies]).reshape(n, 7)
    inverse_mass, inverse_inertia = 1 / masses, 1 / inertia
    invweight = np.column_stack((inverse_mass, inverse_inertia.mean(axis=1)))
    # Free rotations are expressed in the body frame, independent of principal inertia axes.
    dof_translation = np.repeat(inverse_mass[:, None], 3, axis=1)
    dof_angular = inverse_inertia.copy()
    for index, body in enumerate(bodies):
        if body.local_shapes:
            w, x, y, z = body.inertia_rotation
            axes = np.array((
                (1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)),
                (2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)),
                (2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)),
            ))
            rotated_inverse = (axes * inverse_inertia[index]) @ axes.T
            x, y, z = body.com
            cross = np.array(((0., -z, y), (z, 0., -x), (-y, x, 0.)))
            dof_translation[index] += np.diag(cross @ rotated_inverse @ cross.T)
            dof_angular[index] = np.diag(rotated_inverse)
    counts = np.asarray([len(body.collision_geometries()) for body in bodies], dtype=np.int32)
    return dict(
        qpos0=pose.ravel(), qpos_spring=pose.ravel(),
        body_pos=np.vstack(((0, 0, 0), pose[:, :3])), body_quat=np.vstack((_IDENTITY, pose[:, 3:])),
        body_ipos=np.asarray([(0., 0., 0.), *(body.com for body in bodies)]),
        body_iquat=np.asarray([_IDENTITY, *(body.inertia_rotation for body in bodies)]),
        body_mass=np.r_[0., masses],
        body_inertia=np.vstack(((0, 0, 0), inertia)), body_subtreemass=np.r_[masses.sum(), masses],
        body_invweight0=np.vstack(((0, 0), invweight)),
        body_contype=np.r_[int(nstatic > 0), np.ones(n)],
        body_conaffinity=np.r_[int(nstatic > 0), np.ones(n)],
        body_rootid=np.arange(n + 1), body_weldid=np.arange(n + 1),
        body_mocapid=np.full(n + 1, -1), body_jntnum=np.r_[0, np.ones(n)],
        body_jntadr=np.r_[-1, i], body_treeid=np.r_[-1, i],
        body_dofnum=np.r_[0, np.full(n, 6)], body_dofadr=np.r_[-1, i * 6],
        body_geomnum=np.r_[nstatic, counts],
        body_geomadr=np.r_[0 if nstatic else -1, np.cumsum(counts) - counts + nstatic],
        dof_invweight0=np.column_stack((dof_translation, dof_angular)).reshape(-1),
        # 零自由度无惯量矩阵。保留正的统计量默认值供描述符读取。
        meaninertia=float((3 * masses.sum() + inertia.sum()) / (n * 6)) if n else 1.,
    )


def _exclude_pairs(active, body_ids, pairs):
    """Disable exact native geometry pairs before deriving collision tables."""
    size = len(body_ids)
    body_pairs = {}
    for a, b in pairs:
        if not 0 <= a < b < size:
            raise ValueError("collision exclusion requires ordered native geom IDs")
        index = a * (2 * size - a - 1) // 2 + b - a - 1
        active[index] = False
        x, y = sorted((int(body_ids[a]), int(body_ids[b])))
        if 0 < x < y < 32768:
            body_pairs.setdefault((x, y), set()).add((a, b))
    counts = np.bincount(body_ids)
    signatures = tuple((x << 16) + y for (x, y), excluded in sorted(body_pairs.items())
                       if len(excluded) == int(counts[x]) * int(counts[y]))
    return dict(nexclude=len(signatures), exclude_signature=signatures) if signatures else {}


def _collision_fields(geometries, body_ids, weld_ids, *, parents=None, self_collision=True,
                      free_start=None, excluded_geom_pairs=(), no_self_groups=(), geom_contacts=(),
                      contact_pairs=()):
    """Build broadphase bounds and automatic contact pairs in native geom order."""
    # 几何顺序已经冻结。只替换指定行，容量与接触参数共同来自这份声明。
    if geom_contacts:
        updated = list(geometries)
        for index, options in geom_contacts:
            if type(index) is not int or not 0 <= index < len(updated):
                raise ValueError("invalid autonomous geometry contact index")
            geom = updated[index]
            values = dict(options)
            friction = tuple(values.pop(key, current) for key, current in
                             zip(("mu", "mu_torsional", "mu_rolling"), geom.friction, strict=True))
            updated[index] = replace(geom, friction=friction, **values)
        geometries = tuple(updated)
    n = len(geometries)
    codes = np.array([int(_TYPES[g.kind]) for g in geometries], dtype=np.int32)
    geom_size = np.zeros((n, 3))
    centers, extents, radii = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n)
    meshes, heightfields, data_ids = [], [], np.full(n, -1)
    first_mesh_geom = {}
    for i, geom in enumerate(geometries):
        geom_size[i, :len(geom.size)] = geom.size
        if geom.kind == "plane":
            # The Host plane is infinite and bounds extend into its negative half space.
            centers[i, 2] = -types.MJ_MAXVAL / 2
            extents[i] = (types.MJ_MAXVAL, types.MJ_MAXVAL, types.MJ_MAXVAL / 2)
        elif geom.kind == "sphere":
            extents[i] = radii[i] = geom.size[0]
        elif geom.kind in ("cylinder", "capsule", "ellipsoid"):
            if geom.kind == "ellipsoid":
                extent = geom.size
                bound = max(extent)
            else:
                radius, half_height = geom.size
                axial_extent = half_height + radius if geom.kind == "capsule" else half_height
                extent = (radius, radius, axial_extent)
                bound = axial_extent if geom.kind == "capsule" else np.hypot(radius, half_height)
            with np.errstate(over="ignore", under="ignore"):
                bounds = np.asarray((*geom.size, bound), np.float32)
            if not (np.isfinite(bounds) & (bounds > 0)).all():
                raise ValueError(f"{geom.kind} dimensions and bounds require finite positive FP32")
            extents[i], radii[i] = extent, bounds[-1]
        elif geom.kind == "heightfield":
            heights = np.asarray(geom.heightfield, dtype=np.float32)
            if (body_ids[i] != 0 or heights.ndim != 2 or min(heights.shape) < 2
                    or not np.isfinite(heights).all() or np.any((heights < 0) | (heights > 1))):
                raise ValueError("native heightfield requires a static normalized elevation grid")
            # 保留 MuJoCo Heightfield 的局部 Z 范围和独立的薄底座。
            hx, hy, top = geom.size
            base = geom.heightfield_base
            geom_size[i, 2] = (top + 2 * base) / 4
            centers[i, 2], extents[i] = (top - base) / 2., (hx, hy, (top + base) / 2.)
            radii[i] = np.linalg.norm((hx, hy, max(top, base)))
            data_ids[i] = len(heightfields)
            heightfields.append((heights, (hx, hy, top, base)))
        elif geom.kind == "mesh":
            # 相同的声明对象复用资产和局部边界，各 geom 保留自己的位姿与接触参数。
            first = first_mesh_geom.setdefault(id(geom.mesh), i)
            if first == i:
                vertices = geom.mesh.vertices
                lower, upper = vertices.min(axis=0), vertices.max(axis=0)
                centers[i], extents[i] = (upper + lower) / 2, (upper - lower) / 2
                radii[i] = np.linalg.norm(vertices, axis=1).max()
                data_ids[i] = len(meshes)
                meshes.append(geom.mesh)
            else:
                centers[i], extents[i] = centers[first], extents[first]
                radii[i], data_ids[i] = radii[first], data_ids[first]
        else:
            extents[i] = geom.size
            radii[i] = np.linalg.norm(geom.size)

    first, second = np.triu_indices(n, 1)
    body_ids = np.asarray(body_ids, dtype=np.int32)
    geom_welds = np.asarray(weld_ids)[body_ids]
    active = geom_welds[first] != geom_welds[second]
    contype = np.asarray([g.contype for g in geometries], dtype=np.int32)
    affinity = np.asarray([g.conaffinity for g in geometries], dtype=np.int32)
    active &= ((contype[first] & affinity[second]) | (contype[second] & affinity[first])) != 0
    if parents is not None:
        left, right = body_ids[first], body_ids[second]
        parent_weld = np.asarray(weld_ids)[np.asarray(parents)[geom_welds[second]]]
        active &= ~((geom_welds[first] != 0) & (geom_welds[first] == parent_weld))
        if not self_collision:
            # Geometry is ordered by body. The trailing free objects are peers,
            # outside the robot's self-collision policy.
            robot_pair = (left != 0) & (right != 0)
            if free_start is not None:
                robot_pair &= right < free_start
            active &= ~robot_pair
        if no_self_groups:
            groups = np.asarray(no_self_groups)
            if groups.shape != (len(weld_ids),):
                raise ValueError("collision groups must match the native body table")
            group = groups[left]
            active &= ~((group > 0) & (group == groups[right]))
    overrides = np.full(len(first), -1, dtype=np.int32)
    if contact_pairs:
        padding = np.zeros(n)
        for index, (left_geom, right_geom, options) in enumerate(contact_pairs):
            if not 0 <= left_geom < right_geom < n:
                raise ValueError("explicit contact pair requires ascending native geometry indices")
            slot = left_geom * (2 * n - left_geom - 1) // 2 + right_geom - left_geom - 1
            if overrides[slot] >= 0:
                raise ValueError("duplicate explicit contact pair")
            if geom_welds[left_geom] == geom_welds[right_geom]:
                raise ValueError("explicit contact pair cannot join shapes of the same welded body")
            overrides[slot] = index
            active[slot] = True
            extra = max(0., dict(options)["margin"] - geometries[left_geom].margin
                        - geometries[right_geom].margin)
            # Broadphase reads geom bounds. Expand them conservatively while
            # preserving the margin actually applied to every other narrowphase pair.
            for geom in (left_geom, right_geom):
                if geometries[geom].kind != "plane":
                    padding[geom] = max(padding[geom], extra)
        extents += padding[:, None]
        radii += padding
    exclusions = _exclude_pairs(active, body_ids, excluded_geom_pairs) if excluded_geom_pairs else {}
    if np.any((overrides >= 0) & ~active):
        raise ValueError("explicit contact pair conflicts with a source body exclusion")
    auto = np.column_stack((first, second))
    # 从同一张经过 weld/parent 过滤的候选表分流，原生窄相不重复处理有限面。
    surface = np.asarray([isinstance(g.mesh, TriangleMesh) for g in geometries], dtype=bool)
    if np.any(surface & (body_ids != 0)):
        raise ValueError("finite triangle geometry must be attached to world")
    surface_pair = surface[first] | surface[second]
    external = active & surface_pair
    active &= ~surface_pair
    pairs = np.column_stack((np.where(active, overrides, -2), np.full(len(first), -1)))
    a, b = np.minimum(codes[first], codes[second]), np.maximum(codes[first], codes[second])
    count = len(types.GeomType)
    pair_ids = a * (2 * count - a - 1) // 2 + b
    condim = np.asarray([g.condim for g in geometries], dtype=np.int32)
    maximum = int(condim.max(initial=1))
    pair_fields = {}
    if contact_pairs:
        left, right, options = zip(*contact_pairs, strict=True)
        rows = [dict(row) for row in options]
        pair_fields.update(npair=len(rows), pair_geom1=left, pair_geom2=right)
        for key in ("condim", "friction", "solref", "solreffriction", "solimp", "margin", "gap"):
            pair_fields["pair_dim" if key == "condim" else "pair_" + key] = [row[key] for row in rows]
        maximum = max(maximum, max(pair_fields["pair_dim"]))
    terrain = {}
    if heightfields:
        grids, field_sizes = zip(*heightfields, strict=True)
        lengths = tuple(grid.size for grid in grids)
        terrain = dict(nhfield=len(grids), nhfielddata=sum(lengths), hfield_size=field_sizes,
                       hfield_nrow=[grid.shape[0] for grid in grids],
                       hfield_ncol=[grid.shape[1] for grid in grids],
                       hfield_adr=np.r_[0, np.cumsum(lengths[:-1], dtype=np.int32)],
                       hfield_data=np.concatenate([grid.ravel() for grid in grids]))
    body_types = np.zeros(len(weld_ids), dtype=np.int32)
    body_affinities = np.zeros_like(body_types)
    np.bitwise_or.at(body_types, body_ids, contype)
    np.bitwise_or.at(body_affinities, body_ids, affinity)
    return dict(
        body_contype=body_types, body_conaffinity=body_affinities,
        ngeom=n, nmaxcondim=maximum, nmaxpyramid=max(1, 2 * (maximum - 1)),
        geom_type=codes, geom_contype=contype, geom_conaffinity=affinity,
        geom_condim=condim, geom_bodyid=body_ids,
        geom_dataid=data_ids, geom_matid=np.full(n, -1), geom_plugin_index=np.full(n, -1),
        geom_priority=[g.priority for g in geometries], geom_solmix=[g.solmix for g in geometries],
        geom_solref=np.asarray([g.solref for g in geometries]).reshape(n, 2),
        geom_solimp=np.asarray([g.solimp for g in geometries]).reshape(n, 5),
        geom_margin=[g.margin for g in geometries], geom_gap=[g.gap for g in geometries],
        geom_size=geom_size, geom_aabb=np.stack((centers, extents), axis=1),
        geom_rbound=radii, geom_pos=np.asarray([g.position for g in geometries]).reshape(n, 3),
        geom_quat=np.asarray([g.rotation for g in geometries]).reshape(n, 4),
        geom_friction=[g.friction for g in geometries], geom_rgba=np.tile((.5, .5, .5, 1.), (n, 1)),
        nxn_geom_pair=auto, nxn_geom_pair_filtered=auto[active],
        nxn_pairid=pairs, nxn_pairid_filtered=pairs[active],
        geom_pair_type_count=tuple(int(x) for x in np.bincount(
            pair_ids[active], minlength=count * (count + 1) // 2)),
        surface_contacts=prepare_surface_inputs(geometries, auto[external], overrides[external])
        if np.any(external) else None,
        **pair_fields,
        **exclusions,
        **terrain,
        **(mesh_fields(meshes) if meshes else {}),
    )


def _set_equalities(model, mimic, welds, connects, *, joint_equalities=(), tendon_equalities=(),
                    scalar_joint_offset=0):
    # Keep the imported mimic prefix and the native per-type address tables.
    nj, nw, nc = len(mimic) + len(joint_equalities), len(welds), len(connects)
    nt = len(tendon_equalities)
    count = nj + nw + nc + nt
    if not count:
        return
    joint_rows = tuple(
        (follower + scalar_joint_offset, driver + scalar_joint_offset,
         (offset, ratio, 0., 0., 0., 0., 0., 0., 0., 0., 1.), True)
        for driver, follower, ratio, offset in mimic
    )
    polynomial_rows = tuple(
        (first + scalar_joint_offset, second + scalar_joint_offset if second >= 0 else -1,
         (*coefficients, 0., 0., 0., 0., 0., 1.), enabled)
        for first, second, coefficients, enabled, _, _ in joint_equalities
    )
    body_rows = (*welds, *connects)
    tendon_rows = tuple(
        (first, second, (*coefficients, 0., 0., 0., 0., 0., 1.), enabled)
        for first, second, coefficients, enabled, _, _ in tendon_equalities
    )
    obj1, obj2, data, active = zip(*joint_rows, *polynomial_rows,
                                  *(row[:4] for row in body_rows), *tendon_rows, strict=True)
    solref = np.tile(_SOLREF, (count, 1))
    solimp = np.tile(_SOLIMP, (count, 1))
    for index, (_, _, _, _, ref, imp) in enumerate(joint_equalities, start=len(mimic)):
        if ref is not None:
            solref[index] = ref
        if imp is not None:
            solimp[index] = imp
    object_types = [0] * nj
    for index, row in enumerate(body_rows, start=nj):
        site, ref, imp = row[4:] if len(row) == 7 else (False, None, None)
        object_types.append(int(types.ObjType.SITE if site else types.ObjType.BODY))
        if ref is not None:
            solref[index] = ref
        if imp is not None:
            solimp[index] = imp
    for index, (_, _, _, _, ref, imp) in enumerate(tendon_equalities, start=nj + nw + nc):
        object_types.append(int(types.ObjType.UNKNOWN))
        if ref is not None:
            solref[index] = ref
        if imp is not None:
            solimp[index] = imp
    model.update(
        neq=count,
        eq_type=np.repeat((int(types.EqType.JOINT), int(types.EqType.WELD),
                           int(types.EqType.CONNECT), int(types.EqType.TENDON)), (nj, nw, nc, nt)),
        eq_obj1id=obj1,
        eq_obj2id=obj2,
        eq_objtype=object_types,
        eq_active0=active,
        eq_data=np.asarray(data),
        eq_solref=solref,
        eq_solimp=solimp,
        eq_jnt_adr=np.arange(nj, dtype=np.int32),
        eq_wld_adr=np.arange(nj, nj + nw, dtype=np.int32),
        eq_connect_adr=np.arange(nj + nw, nj + nw + nc, dtype=np.int32),
        eq_ten_adr=np.arange(nj + nw + nc, count, dtype=np.int32),
    )


def put_primitive_model(bodies, statics, *, timestep, gravity, integrator, welds=(), connects=(),
                        excluded_geom_pairs=(), geom_contacts=(), contact_pairs=()):
    """Upload validated primitive bodies and optional native body equalities."""
    n = len(bodies)
    # 无动态体时保留 world 与其静态几何，DOF 和 joint 均为空。
    geometries = (*statics, *(shape for body in bodies for shape in body.collision_geometries()))
    model = _topology(n)
    model.update(_body_fields(bodies, len(statics)))
    ids = np.repeat(np.arange(n + 1), model["body_geomnum"])
    model.update(_collision_fields(geometries, ids, model["body_weldid"],
                                   excluded_geom_pairs=excluded_geom_pairs, geom_contacts=geom_contacts,
                                   contact_pairs=contact_pairs))
    _set_equalities(model, (), welds, connects)
    return _upload_model(model, timestep, gravity, integrator)


def _upload_model(model, timestep, gravity, integrator):
    n = model["njnt"]
    modes = {"euler": types.IntegratorType.EULER, "rk4": types.IntegratorType.RK4,
             "implicitfast": types.IntegratorType.IMPLICITFAST}
    if integrator not in modes:
        raise ValueError("native compilation requires Euler, RK4 or implicitfast")
    option = dict(
        timestep=timestep, gravity=gravity, wind=(0., 0., 0.), magnetic=(0., -.5, 0.),
        density=0., viscosity=0., tolerance=1e-8, ls_tolerance=.01, ccd_tolerance=1e-6,
        integrator=int(modes[integrator]), solver=int(types.SolverType.NEWTON),
        cone=int(types.ConeType.PYRAMIDAL), iterations=100, ls_iterations=50,
        ccd_iterations=35, sdf_initpoints=40, sdf_iterations=10, impratio_invsqrt=1.,
        ls_parallel_min_step=1e-6, broadphase=types.BroadphaseType.NXN,
        broadphase_filter=types.BroadphaseFilter.PLANE | types.BroadphaseFilter.SPHERE |
                          types.BroadphaseFilter.OBB,
        graph_conditional=True, run_collision_detection=True, contact_sensor_maxmatch=64,
    )
    model.update(
        opt=_upload(types.Option, option, {"*": 1}),
        stat=_upload(types.Statistic, {"meaninertia": model.pop("meaninertia")}, {"*": 1}),
        callback=types.Callback(), block_dim=types.BlockDim(),
    )
    if "jnt_solref" not in model:
        # Primitive-only scenes have no authored constraints.
        model.update(jnt_solref=np.tile(_SOLREF, (n, 1)), jnt_solimp=np.tile(_SOLIMP, (n, 1)),
                     dof_solref=np.tile(_SOLREF, (model["nv"], 1)),
                     dof_solimp=np.tile(_SOLIMP, (model["nv"], 1)))
    model.setdefault("ten_wrapadr_site", [0])
    sizes = {"*": 1, **{f.name: model.get(f.name, 0) for f in fields(types.Model) if f.type is int}}
    result = _upload(types.Model, model, sizes)
    if "cross_branch_armature" in model:
        result._cross_branch_armature = model["cross_branch_armature"]
    if "wrapped_armature_segments" in model:
        result._wrapped_armature_segments = model["wrapped_armature_segments"]
    surface_contacts = model.get("surface_contacts")
    if surface_contacts is not None:
        result._surface_contacts = surface_contacts
    return result


SPARSE_JACOBIAN_INPUT_CONTRACT = 1
SPARSE_TENDON_ARMATURE_INPUT_CONTRACT = 1


def make_primitive_data(model, qpos, static_positions, static_rotations, *, nworld, nconmax, njmax,
                        qvel=None, ctrl=None, generalized_force=None, static_geom_ids=None, keyframe_reset=None):
    """Allocate one bank with authored state and the static frames skipped by forward."""
    # Dense Jacobian pads DOFs to four and constraints to the JTDAJ tile.
    sizes = {"*": 1, **{f.name: getattr(model, f.name) for f in fields(types.Model) if f.type is int}}
    njpad = ((njmax + types.TILE_SIZE_JTDAJ_DENSE - 1)
             // types.TILE_SIZE_JTDAJ_DENSE * types.TILE_SIZE_JTDAJ_DENSE)
    sizes.update(nworld=nworld, naconmax=nconmax * nworld, njmax=njmax,
                 njmax_pad=njpad, naccdmax=nconmax * nworld)
    nv, nvpad = model.nv, model.nv_pad
    contact = _upload(types.Contact, {
        "efc_address": np.full((sizes["naconmax"], model.nmaxpyramid), -1, dtype=np.int32)
    }, sizes)
    constraints = _upload(types.Constraint, {}, sizes)
    # 稀疏约束按真实行数保留 CSR 索引，最坏情形每行至多 nv 列。
    # 质量矩阵和 LDL 分解采用模型拓扑已生成的压缩地址空间。
    constraints.J_rownnz = wp.zeros((nworld, njmax if model.is_sparse else 0), dtype=int)
    constraints.J_rowadr = wp.zeros((nworld, njmax if model.is_sparse else 0), dtype=int)
    if model.is_sparse:
        constraints.J_colind = wp.zeros((nworld, 1, njmax * nv), dtype=int)
        constraints.J = wp.zeros((nworld, 1, njmax * nv), dtype=float)
        mass_shape, factor_shape = (nworld, 1, model.nM), (nworld, 1, model.nC)
    else:
        constraints.J_colind = wp.zeros((nworld, 0, 0), dtype=int)
        constraints.J = wp.zeros((nworld, njpad, nvpad), dtype=float)
        mass_shape, factor_shape = (nworld, nvpad, nvpad), (nworld, nv, nv)

    # Kinematics omits world-body and world-geom updates, so seed their frames.
    identity3 = np.eye(3)
    xpos = np.zeros((model.ngeom, 3))
    xmat = np.tile(identity3, (model.ngeom, 1, 1))
    static_geoms = slice(0, len(static_positions)) if static_geom_ids is None else list(static_geom_ids)
    xpos[static_geoms] = np.asarray(static_positions).reshape(-1, 3)
    xmat[static_geoms] = np.asarray(static_rotations).reshape(-1, 3, 3)
    xquat = np.tile(_IDENTITY, (nworld, model.nbody, 1))
    matrices = np.tile(identity3, (nworld, model.nbody, 1, 1))
    inputs = {}
    if model.nmocap:
        ids = model.mocap_bodyid.numpy()
        inputs["mocap_pos"] = np.tile(model.body_pos.numpy().reshape(-1, 3)[ids], (nworld, 1, 1))
        inputs["mocap_quat"] = np.tile(model.body_quat.numpy().reshape(-1, 4)[ids], (nworld, 1, 1))
    if keyframe_reset is not None:
        ctrl = np.array(ctrl, dtype=float, copy=True)
        for index, value in keyframe_reset.ctrl:
            ctrl[index] = value
        act = np.zeros((nworld, model.na))
        for index, value in keyframe_reset.act:
            act[:, index] = value
        inputs.update(time=np.full(nworld, keyframe_reset.time), act=act)
        for index, position, rotation in keyframe_reset.mocap:
            inputs["mocap_pos"][:, index] = position
            inputs["mocap_quat"][:, index] = rotation
    return _upload(types.Data, dict(**inputs,
        nworld=nworld, naconmax=nworld * nconmax, naccdmax=nworld * nconmax,
        njmax=njmax, njmax_pad=njpad, njmax_nnz=njmax * nv,
        contact=contact, efc=constraints, qpos=np.tile(qpos, (nworld, 1)),
        qvel=None if qvel is None else np.tile(qvel, (nworld, 1)),
        ctrl=None if ctrl is None else np.tile(ctrl, (nworld, 1)),
        # Initialize both banks from the compiled flags, including disabled welds.
        eq_active=np.tile(model.eq_active0.numpy() if model.neq else np.empty(0, bool),
                          (nworld, 1)),
        qfrc_applied=None if generalized_force is None else np.tile(generalized_force, (nworld, 1)),
        xquat=xquat, xmat=matrices, ximat=matrices,
        geom_xpos=np.tile(xpos, (nworld, 1, 1)),
        geom_xmat=np.tile(xmat, (nworld, 1, 1, 1)),
        qM=np.zeros(mass_shape), qLD=np.zeros(factor_shape),
        nisland=np.zeros((nworld,), dtype=np.int32), tree_island=np.zeros((nworld, model.ntree), dtype=np.int32),
    ), sizes)



@dataclass(frozen=True)
class ScalarJoint:
    """One scalar joint and affine actuator from the PHYMEO compiler."""

    kind: str
    axis: tuple
    limits: tuple
    armature: float
    damping: float
    frictionloss: float
    kp: float
    kd: float
    effort_limit: float
    constraint: JointConstraint = JointConstraint()


def _articulated_topology(parents, limited, *, floating=False, free_count=0,
                          floating_scalar_count=None):
    """Lower one articulation and independent free joints in a common index space."""
    parents = np.asarray(parents, dtype=np.int32)
    n = len(parents)
    ids = np.arange(n, dtype=np.int32)
    # 固定树没有标量坐标，场景仍可包含独立自由体或自由根。
    if np.any(parents < -1) or np.any(parents >= ids):
        raise ValueError("articulated topology requires parent-before-child coordinates")
    body_ids = ids + 2
    body_count = n + 2 + free_count
    root_width = 6 if floating else 0
    scalar_end = n + root_width
    nv = scalar_end + 6 * free_count
    padded = _dense_dof_width(nv)

    # Body paths exclude the base; each RNE branch prepends that body once.
    body_paths = []
    for i, parent in enumerate(parents):
        body_paths.append((i,) if parent < 0 else (i, *body_paths[parent]))

    # Native DOF ancestry chains within FREE before entering scalar children.
    # 混合场景中浮动树优先排列。固定树的首个标量自由度从 world 起算。
    if floating_scalar_count is None:
        floating_scalar_count = n if floating else 0
    root_parents = np.where(ids < floating_scalar_count, root_width - 1, -1)
    scalar_parents = np.where(parents < 0, root_parents, parents + root_width)
    free_ids = np.arange(free_count)
    free_dofs = scalar_end + 6 * free_ids
    extra_dofs = np.arange(scalar_end, nv)
    free_bodies = n + 2 + free_ids
    dof_parents = np.r_[np.arange(root_width) - 1, scalar_parents,
                        np.where((extra_dofs - scalar_end) % 6 == 0, -1, extra_dofs - 1)]
    dofs = np.arange(nv)
    paths = []
    for i, parent in enumerate(dof_parents):
        paths.append((i,) if parent < 0 else (i, *paths[parent]))
    sizes = np.asarray([len(path) for path in paths], dtype=np.int32)
    roots = np.flatnonzero(dof_parents < 0)
    tree_ends = np.r_[roots, nv]
    tree_sizes = np.diff(tree_ends)
    tree_ids = np.repeat(np.arange(len(roots)), tree_sizes)
    if not np.array_equal(roots[tree_ids], [path[-1] for path in paths]):
        raise ValueError("articulated topology requires contiguous depth-first DOF subtrees")
    tiles = tuple(types.TileSet(adr=wp.array(roots[tree_sizes == width], dtype=int), size=int(width))
                  for width in np.unique(tree_sizes))

    offsets = np.r_[0, np.cumsum(sizes)].astype(np.int32)
    rows = np.repeat(dofs, sizes)
    packed_cols = np.asarray([j for path in paths for j in path], dtype=np.int32)
    compact_cols = np.asarray([j for path in paths for j in reversed(path)], dtype=np.int32)
    lookup = np.full((nv, nv), -1, dtype=np.int32)
    lookup[rows, packed_cols] = np.arange(offsets[-1])
    affects = lookup >= 0
    ancestors = np.zeros((body_count, padded), dtype=np.int32)
    ancestors[1, :root_width] = 1
    ancestors[2:n + 2, :nv] = affects[root_width:scalar_end]
    ancestors[free_bodies, :nv] = affects[free_dofs + 5]
    drows, dcols = np.nonzero(affects | affects.T)
    gather_cols = [(*path, *(np.flatnonzero(affects[i + 1:, i]) + i + 1))
                   for i, path in enumerate(paths)]
    gather_offsets = np.r_[0, np.cumsum([len(columns) for columns in gather_cols], dtype=np.intp)]
    gather_i = np.repeat(dofs, np.diff(gather_offsets))
    gather_j = np.asarray([j for row in gather_cols for j in row], dtype=np.int32)

    # Sparse companion metadata retains the frozen compact address convention.
    levels = [[] for _ in range(int(sizes.max(initial=0)) - 1)]
    for child, path in enumerate(paths):
        for parent in path[1:]:
            address = offsets[child + 1] - (sizes[child] - sizes[parent]) - 1
            levels[sizes[parent] - 1].append((parent, child, address))
    updates = [entry for level in levels for entry in level]
    tri_rows, tri_cols = np.tril_indices(nv)
    depths = np.r_[0, 1, [len(path) + 1 for path in body_paths], np.ones(free_count, dtype=int)]
    leaves = np.flatnonzero(np.bincount(parents + 1, minlength=n + 1)[1:] == 0)
    branches = (tuple((1, *(j + 2 for j in reversed(body_paths[i]))) for i in leaves)
                + tuple((body,) for body in free_bodies))
    joint_offset = int(floating)
    q_offset = root_width + joint_offset
    scalar_dofs = ids + root_width
    base_address = 0 if floating else -1
    tree_bodies = np.bincount(tree_ids[scalar_dofs], minlength=len(roots))
    if floating:
        tree_bodies[0] += 1
    tree_bodies[tree_ids[free_dofs]] = 1
    free_joints = n + joint_offset + free_ids
    return dict(
        nq=n + q_offset + 7 * free_count, nv=nv, njnt=n + joint_offset + free_count,
        nbody=body_count, nu=n, nJmom=n, nv_pad=padded,
        nC=int(offsets[-1]), nM=int(offsets[-1]), nD=len(drows),
        ntree=len(roots), nbranch=len(branches),
        body_tree=tuple(wp.array(np.flatnonzero(depths == level), dtype=int)
                        for level in range(int(depths.max()) + 1)),
        body_branches=[body for branch in branches for body in branch],
        body_branch_start=np.r_[0, np.cumsum([len(branch) for branch in branches])],
        body_isdofancestor=ancestors,
        body_parentid=np.r_[0, 0, parents + 2, np.zeros(free_count, dtype=int)],
        body_rootid=np.r_[0, np.ones(n + 1), free_bodies],
        body_weldid=np.r_[0, joint_offset, body_ids, free_bodies],
        body_mocapid=np.full(body_count, -1),
        body_jntnum=np.r_[0, joint_offset, np.ones(n + free_count)],
        body_jntadr=np.r_[-1, base_address, ids + joint_offset, free_joints],
        body_dofnum=np.r_[0, root_width, np.ones(n), np.full(free_count, 6)],
        body_dofadr=np.r_[-1, base_address, scalar_dofs, free_dofs],
        body_treeid=np.r_[-1, base_address, tree_ids[scalar_dofs], tree_ids[free_dofs]],
        dof_bodyid=np.r_[np.ones(root_width), body_ids, np.repeat(free_bodies, 6)],
        dof_jntid=np.r_[np.zeros(root_width), ids + joint_offset, np.repeat(free_joints, 6)],
        dof_parentid=dof_parents,
        dof_treeid=tree_ids, dof_Madr=offsets[:-1], tree_bodynum=tree_bodies,
        tree_dofadr=roots, tree_dofnum=tree_sizes,
        jnt_bodyid=np.r_[np.ones(joint_offset), body_ids, free_bodies],
        jnt_qposadr=np.r_[np.zeros(joint_offset), ids + q_offset, n + q_offset + 7 * free_ids],
        jnt_dofadr=np.r_[np.zeros(joint_offset), scalar_dofs, free_dofs],
        jnt_limited=np.r_[np.zeros(joint_offset), limited, np.zeros(free_count)],
        jnt_limited_slide_hinge_adr=ids[limited] + joint_offset,
        M_rownnz=sizes, M_rowadr=offsets[:-1], M_colind=compact_cols,
        mapM2M=lookup[rows, compact_cols],
        dof_tri_row=tri_rows, dof_tri_col=tri_cols, qM_tiles=tiles,
        qM_fullm_i=rows, qM_fullm_j=packed_cols, qM_fullm_elemid=lookup,
        qD_fullm_i=drows, qD_fullm_j=dcols, qM_mulm_rowadr=gather_offsets,
        qM_mulm_col=gather_j, qM_mulm_madr=lookup[np.maximum(gather_i, gather_j),
                                                  np.minimum(gather_i, gather_j)],
        qLD_updates=tuple(wp.array(level, dtype=wp.vec3i) for level in levels),
        qLD_all_updates=updates or [(0, 0, 0)],
        qLD_level_offsets=np.r_[0, np.cumsum([len(level) for level in levels])],
    )


STAGE_JOINT_INPUT_CONTRACT = 7


@dataclass(frozen=True)
class JointTreeBody:
    position: tuple
    rotation: tuple
    mass: float
    inertia: tuple
    com: tuple
    inertia_rotation: tuple
    shapes: tuple


def put_stage_joint_model(bodies, statics, joints, qpos, weights, inertia_trace, *,
                          timestep, gravity, integrator, body_parents, parent_filters,
                          welds=(), connects=(), excluded_geom_pairs=(), no_self_groups=(),
                          sites=(), spatial_actuators=(), actuator_acceleration=(), joint_equalities=(),
                          tendons=(), tendon_actuators=(), tendon_equalities=(),
                          managed_drives=(), mimic=(), geom_contacts=(), contact_pairs=(), mocap_ids=()):
    """Build native joint blocks directly on their owning authored body."""
    joint_body = np.asarray([row[0] for row in joints], dtype=np.int32)
    kinds = {"free": (types.JointType.FREE, 7, 6), "ball": (types.JointType.BALL, 4, 3),
             "slide": (types.JointType.SLIDE, 1, 1), "hinge": (types.JointType.HINGE, 1, 1)}
    widths = [kinds[row[1]] for row in joints]
    enums, qwidths, vwidths = zip(*widths, strict=True) if widths else ((), (), ())
    qstart = np.r_[0, np.cumsum(qwidths, dtype=np.int32)]
    vstart = np.r_[0, np.cumsum(vwidths, dtype=np.int32)]
    dof_joint = np.repeat(np.arange(len(joints)), vwidths)
    dof_body = joint_body[dof_joint]
    nv, nbody = len(dof_body), len(bodies) + 1
    vrows = np.arange(nv, dtype=np.int32)
    dof_counts = np.bincount(dof_body, minlength=nbody)
    dof_starts = np.r_[0, np.cumsum(dof_counts[:-1])]
    dof_ends = dof_starts + dof_counts - 1
    joint_counts = np.bincount(joint_body, minlength=nbody)
    joint_starts = np.r_[0, np.cumsum(joint_counts[:-1])]
    body_parents = np.asarray((0, *body_parents), dtype=np.int32)
    if body_parents.shape != (nbody,) or any(
        not 0 <= parent < i for i, parent in enumerate(body_parents[1:], 1)
    ):
        raise ValueError("Stage joints require parent-before-child body references")
    if len(parent_filters) != len(bodies):
        raise ValueError("Stage parent collision filters must match the native body table")
    depths, roots, paths, weld_ids, last_dof = [0], [0], [()], [0], [-1]
    for body, parent in enumerate(body_parents[1:], 1):
        depths.append(depths[parent] + 1)
        roots.append(roots[parent] if parent else body)
        paths.append((*paths[parent], body))
        weld_ids.append(body if dof_counts[body] else weld_ids[parent])
        last_dof.append(dof_ends[body] if dof_counts[body] else last_dof[parent])
    last_dof = np.asarray(last_dof)
    parents = np.where(vrows == dof_starts[dof_body], last_dof[body_parents[dof_body]], vrows - 1)
    # Reuse the mass and factor address construction for the actual DOF chains.
    model = _articulated_topology(parents, np.zeros(nv, dtype=bool))
    ancestor = np.asarray(model["body_isdofancestor"])[last_dof + 2]
    body_tree = np.full(nbody, -1, dtype=np.int32)
    moving = last_dof >= 0
    body_tree[moving] = np.asarray(model["dof_treeid"])[last_dof[moving]]
    inverse, body_weights = weights
    leaves = np.flatnonzero(np.bincount(body_parents[1:], minlength=nbody)[1:] == 0) + 1
    branches = [paths[leaf] for leaf in leaves]
    zero = (0., 0., 0.)
    masses = np.asarray([0., *(body.mass for body in bodies)])
    subtree_mass = masses.copy()
    for body in range(nbody - 1, 0, -1):
        subtree_mass[body_parents[body]] += subtree_mass[body]
    limited = np.asarray([row[4] is not None for row in joints], dtype=bool)
    ball = np.asarray(enums) == types.JointType.BALL
    counts = np.asarray([len(statics), *(len(body.shapes) for body in bodies)])
    model.update(
        nq=int(qstart[-1]), nv=nv, nu=0, nJmom=0, njnt=len(joints), nbody=nbody,
        nbranch=len(branches), qpos0=qpos, qpos_spring=qpos,
        meaninertia=inertia_trace / nv if nv else 1., dof_invweight0=inverse,
        body_invweight0=((0., 0.), *body_weights),
        body_pos=(zero, *(body.position for body in bodies)),
        body_quat=(_IDENTITY, *(body.rotation for body in bodies)),
        body_ipos=(zero, *(body.com for body in bodies)),
        body_iquat=(_IDENTITY, *(body.inertia_rotation for body in bodies)),
        body_mass=masses, body_inertia=(zero, *(body.inertia for body in bodies)),
        body_mocapid=np.full(nbody, -1), body_geomnum=counts,
        body_geomadr=np.where(counts, np.cumsum(counts) - counts, -1),
        body_contype=(counts != 0), body_conaffinity=(counts != 0),
        body_tree=tuple(wp.array(np.flatnonzero(np.asarray(depths) == level), dtype=int)
                        for level in range(max(depths) + 1)),
        body_branches=[body for path in branches for body in path],
        body_branch_start=np.r_[0, np.cumsum([len(path) for path in branches])],
        body_isdofancestor=ancestor, body_subtreemass=subtree_mass,
        body_parentid=body_parents, body_rootid=roots,
        body_weldid=weld_ids, body_treeid=body_tree,
        body_jntnum=joint_counts, body_jntadr=np.where(joint_counts, joint_starts, -1),
        body_dofnum=dof_counts, body_dofadr=np.where(dof_counts, dof_starts, -1),
        dof_bodyid=dof_body, dof_jntid=dof_joint, dof_parentid=parents,
        tree_bodynum=np.bincount(body_tree[body_tree >= 0], minlength=model["ntree"]),
        jnt_bodyid=joint_body, jnt_qposadr=qstart[:-1], jnt_dofadr=vstart[:-1], jnt_type=enums,
        jnt_pos=[row[2] for row in joints], jnt_axis=[row[3] for row in joints],
        jnt_limited=limited, jnt_range=[row[4] or (0., 0.) for row in joints],
        jnt_limited_ball_adr=np.flatnonzero(limited & ball),
        jnt_limited_slide_hinge_adr=np.flatnonzero(limited & ~ball),
        dof_armature=[v for row, width in zip(joints, vwidths) for v in (row[5] or (0.,)*width)],
        dof_frictionloss=[v for row, width in zip(joints, vwidths) for v in (row[6] or (0.,)*width)],
        dof_damping=[damping for row in joints for damping in row[8]],
    )
    compile_constraints(model, tree_constraints(joints))
    if mocap_ids:
        model["body_mocapid"][list(mocap_ids)] = np.arange(len(mocap_ids))
        model.update(nmocap=len(mocap_ids), mocap_bodyid=mocap_ids)
    geometries = (*statics, *(geom for body in bodies for geom in body.shapes))
    owners = np.repeat(np.arange(nbody), counts)
    collision_parents = np.where((False, *parent_filters), body_parents, 0)
    model.update(_collision_fields(geometries, owners, model["body_weldid"],
                                   parents=collision_parents,
                                   excluded_geom_pairs=excluded_geom_pairs, no_self_groups=no_self_groups,
                                   geom_contacts=geom_contacts, contact_pairs=contact_pairs))
    if sites:
        owners, positions, rotations = zip(*sites, strict=True)
        model.update(nsite=len(sites), site_bodyid=owners, site_pos=positions, site_quat=rotations)
    _set_tendons(model, tendons)
    _set_wrapped_armature(model, tendons)
    _set_cross_branch_armature(model, tendons, nv)
    if managed_drives:
        indices, joints, scales = zip(*managed_drives, strict=True)
        _set_managed_joint_actuators(model, np.asarray(indices), joints, scales)
    _set_imported_actuators(
        model, tendons, tendon_actuators, spatial_actuators, actuator_acceleration=actuator_acceleration,
    )
    _set_equalities(model, mimic, welds, connects, joint_equalities=joint_equalities,
                    tendon_equalities=tendon_equalities)
    return _upload_model(model, timestep, gravity, integrator)


def _retain_fixed_bodies(model, rows, weights, *, floating):
    """Remap DOF and joint ownership to the complete parent-before-child body tree."""
    nscalar = model["nu"]
    free_start = nscalar + 2
    count = len(rows)
    moving = {row[1]: i for i, row in enumerate(rows, 1) if row[1] >= 0}
    if set(moving) != set(range(nscalar)):
        raise ValueError("fixed body layout must bind each scalar joint exactly once")
    extras = model["nbody"] - free_start
    parents = np.asarray([0, *(r[0] for r in rows), *(0,) * extras], dtype=np.int32)
    if any(not 0 <= parent < i for i, parent in enumerate(parents[1:], 1)):
        raise ValueError("fixed body layout requires parent-before-child references")
    old_ids = [0, 1, *(moving[i] for i in range(nscalar)),
               *range(count + 1, count + 1 + extras)]
    old = {body: i for i, body in enumerate(old_ids)}
    links = count + 1 + extras
    welds, roots, depths, branches = [0], [0], [0], [()]
    source = [0]
    for body, parent in enumerate(parents[1:], 1):
        index = old.get(body, 0)
        has_joint = index >= (1 if floating else 2)
        source.append(index)
        welds.append(body if has_joint else welds[parent])
        roots.append(roots[parent] if parent else body)
        depths.append(depths[parent] + 1)
        branches.append((*branches[parent], body))
    leaf = np.flatnonzero(np.bincount(parents[1:], minlength=links)[1:] == 0) + 1
    paths = [branches[i] for i in leaf]
    ancestor = np.asarray(model["body_isdofancestor"])[[old[weld] for weld in welds]]
    tree_ids = np.asarray(model["body_treeid"])[[old[weld] for weld in welds]]
    addresses = np.asarray(old_ids)
    tail = slice(free_start, None)
    zero = (0., 0., 0.)
    model.update(
        nbody=links, nbranch=len(paths), body_parentid=parents, body_rootid=roots, body_weldid=welds,
        body_tree=tuple(wp.array(np.flatnonzero(np.asarray(depths) == depth), dtype=int)
                        for depth in range(max(depths) + 1)),
        body_branches=[i for path in paths for i in path],
        body_branch_start=np.r_[0, np.cumsum([len(path) for path in paths])],
        body_mocapid=np.full(links, -1), body_isdofancestor=ancestor, body_treeid=tree_ids,
        tree_bodynum=np.bincount(tree_ids[tree_ids >= 0], minlength=model["ntree"]),
        dof_bodyid=addresses[np.asarray(model["dof_bodyid"], dtype=int)],
        jnt_bodyid=addresses[np.asarray(model["jnt_bodyid"], dtype=int)],
        body_mass=np.r_[0., [row[4] for row in rows], model["body_mass"][tail]],
        body_pos=(zero, *(row[2] for row in rows), *model["body_pos"][tail]),
        body_quat=(_IDENTITY, *(row[3] for row in rows), *model["body_quat"][tail]),
        body_ipos=(zero, *(row[5] for row in rows), *model["body_ipos"][tail]),
        body_inertia=(zero, *(row[6] for row in rows), *model["body_inertia"][tail]),
        body_iquat=(_IDENTITY, *(row[7] for row in rows), *model["body_iquat"][tail]),
        body_invweight0=np.vstack((np.zeros((1, 2)), weights, model["body_invweight0"][tail])),
    )
    for field in ("body_jntnum", "body_jntadr", "body_dofnum", "body_dofadr"):
        model[field] = np.asarray(model[field])[source]


TENDON_INPUT_CONTRACT = 4
TENDON_GENERAL_ACTUATOR_INPUT_CONTRACT = 1
MUSCLE_ACTUATOR_INPUT_CONTRACT = 1
DC_MOTOR_INPUT_CONTRACT = 1
SPATIAL_ACTUATOR_INPUT_CONTRACT = 1
JOINT_ACTUATOR_INPUT_CONTRACT = 1


def _set_tendons(model, tendons):
    """Bind authored tendon paths and constitutive parameters to native rows."""
    if not tendons:
        return
    offsets, wrap_type, objects, parameters, columns = [], [], [], [], []
    fixed, fixed_ids, pairs, pair_ids, site_ids = [], [], [], [], []
    site_counts, limits, geom_ids, geom_tendons, pulley_scale = [], [], [], [], []
    kinds = {name: int(types.WrapType[name.upper()])
             for name in ("joint", "site", "sphere", "cylinder", "pulley")}
    for tendon_id, (kind, path, col, _length, _weight, bounds, *_options) in enumerate(tendons):
        start = len(objects)
        offsets.append(start)
        objects.extend(i for _, i, _ in path)
        parameters.extend(value for _, _, value in path)
        columns.append(col)
        limits.append(bounds is not None)
        wrap_type.extend(kinds[tag] for tag, _, _ in path)
        site_counts.append(len(path) if all(tag == "site" for tag, _, _ in path) else 0)
        if kind == "fixed":
            fixed.extend(range(start, start + len(path)))
            fixed_ids.extend([tendon_id] * len(path))
        rate = 1.
        for offset, (tag, _, parameter) in enumerate(path):
            if tag == "pulley":
                rate = 1. / parameter
            elif tag in {"sphere", "cylinder"}:
                geom_ids.append(start + offset)
                geom_tendons.append(tendon_id)
            elif tag == "site":
                site_ids.append(start + offset)
                if offset + 1 < len(path) and path[offset + 1][0] == "site":
                    pairs.append(start + offset)
                    pair_ids.append(tendon_id)
            pulley_scale.append(rate)
    nnz = [len(row) for row in columns]
    model.update(
        ntendon=len(tendons), nwrap=len(objects), nJten=sum(nnz), max_ten_J_rownnz=max(nnz),
        tendon_adr=offsets, tendon_num=[len(row[1]) for row in tendons],
        wrap_type=wrap_type, wrap_objid=objects, wrap_prm=parameters,
        tendon_jnt_adr=fixed_ids, wrap_jnt_adr=fixed,
        tendon_site_pair_adr=pair_ids, wrap_site_pair_adr=pairs, wrap_site_adr=site_ids,
        wrap_geom_adr=geom_ids, tendon_geom_adr=geom_tendons,
        ten_wrapadr_site=np.r_[0, np.cumsum(site_counts)], ten_wrapnum_site=site_counts,
        wrap_pulley_scale=pulley_scale,
        ten_J_rownnz=nnz, ten_J_rowadr=np.r_[0, np.cumsum(nnz[:-1])],
        ten_J_colind=[column for row in columns for column in row],
        tendon_limited=limits, tendon_limited_adr=np.flatnonzero(limits),
        tendon_range=[row[5] or (0., 0.) for row in tendons],
        tendon_length0=[row[3] for row in tendons],
        tendon_stiffness=[row[9] for row in tendons], tendon_damping=[row[10] for row in tendons],
        tendon_frictionloss=[row[11] for row in tendons],
        tendon_stiffnesspoly=[row[15] for row in tendons],
        tendon_dampingpoly=[row[16] for row in tendons],
        tendon_armature=[row[17] for row in tendons],
        tendon_lengthspring=[row[12] or (row[3], row[3]) for row in tendons],
        tendon_invweight0=[row[4] for row in tendons], tendon_margin=[row[6] for row in tendons],
        tendon_solref_lim=[row[7] or _SOLREF for row in tendons],
        tendon_solimp_lim=[row[8] or _SOLIMP for row in tendons],
        tendon_solref_fri=[row[13] or _SOLREF for row in tendons],
        tendon_solimp_fri=[row[14] or _SOLIMP for row in tendons],
    )


def _set_wrapped_armature(model, tendons):
    """Prepare the path segments after the first geometry in each inertial tendon.

    The existing native bias calculation ends at the first geometry. This table
    supplies the remaining straight and wrapped sections to the frontend.
    """
    if not tendons:
        return
    wrap_slots = {address: slot for slot, address in enumerate(model["wrap_geom_adr"])}
    segments = []
    for tendon_id, row in enumerate(tendons):
        if not row[17]:
            continue
        path = row[1]
        start = next((i - 1 for i, item in enumerate(path) if item[0] in {"sphere", "cylinder"}), None)
        if start is None:
            continue
        offset = model["tendon_adr"][tendon_id]
        i = start
        while i + 1 < len(path):
            tag, index, _ = path[i + 1]
            if path[i][0] != "site" or tag == "pulley":
                i += 1
                continue
            if tag == "site":
                segments.append((tendon_id, path[i][1], index, -1, -1, 0, offset + i))
                i += 1
            else:
                segments.append((tendon_id, path[i][1], path[i + 2][1], index,
                                 wrap_slots[offset + i + 1], int(tag == "cylinder"), offset + i + 1))
                i += 2
    if segments:
        model["wrapped_armature_segments"] = wp.array(np.asarray(segments, np.int32).reshape(-1), dtype=int)


def _set_coupled_sparse_mass_layout(model, pairs):
    """Add cross-branch inertia entries and the symbolic closure for reverse LDL.

    model is the mutable upload descriptor. pairs contains lower-triangle
    DOF indices. Original CRB chain slots and kinematic ancestry stay intact.
    """
    nv = model["nv"]
    rows, cols = model["qM_fullm_i"], model["qM_fullm_j"]
    lower = [set() for _ in range(nv)]
    for i, j in zip(rows, cols, strict=True):
        if i != j:
            lower[i].add(j)
    for i, j in pairs:
        lower[i].add(j)

    # Reverse elimination introduces fill between all lower neighbors.
    # The maximum lower neighbor owns the preceding row prefix.
    factor_parent = [-1] * nv
    for i in reversed(range(nv)):
        if lower[i]:
            parent = max(lower[i])
            factor_parent[i] = parent
            lower[parent].update(lower[i] - {parent})

    compact = []
    for i, parent in enumerate(factor_parent):
        prefix = compact[parent] if parent >= 0 else ()
        compact.append((*prefix, i))

    # Append structural zeros where a factor prefix needs a new slot. Native
    # CRB clears qM and still fills only the original, contiguous ancestor chains.
    addresses = model["qM_fullm_elemid"]
    extra = [(i, j) for i, row in enumerate(compact) for j in row if addresses[i, j] < 0]
    extra_i, extra_j = np.asarray(extra, dtype=np.int32).T
    addresses[extra_i, extra_j] = np.arange(len(rows), len(rows) + len(extra), dtype=np.int32)
    sizes = np.asarray([len(row) for row in compact], dtype=np.int32)
    offsets = np.r_[0, np.cumsum(sizes)].astype(np.int32)
    factor_rows = np.repeat(np.arange(nv), sizes)
    factor_cols = np.asarray([j for row in compact for j in row], dtype=np.int32)
    levels = [[] for _ in range(int(sizes.max()) - 1)]
    for k, row in enumerate(compact):
        for entry, i in enumerate(row[:-1]):
            levels[sizes[i] - 1].append((i, k, offsets[k] + entry))

    # Native factorization assumes the source row starts with exactly the
    # target row's columns. The same levels also drive triangular substitution.
    dense_rows, dense_cols = np.nonzero((addresses >= 0) | (addresses.T >= 0))
    gather_offsets = np.r_[0, np.cumsum(np.bincount(dense_rows, minlength=nv))]
    model.update(
        nM=len(rows) + len(extra), nC=int(offsets[-1]), nD=len(dense_rows),
        qM_fullm_i=np.r_[rows, extra_i], qM_fullm_j=np.r_[cols, extra_j],
        M_rownnz=sizes, M_rowadr=offsets[:-1], M_colind=factor_cols,
        mapM2M=addresses[factor_rows, factor_cols],
        qD_fullm_i=dense_rows, qD_fullm_j=dense_cols,
        qM_mulm_rowadr=gather_offsets, qM_mulm_col=dense_cols,
        qM_mulm_madr=addresses[np.maximum(dense_rows, dense_cols), np.minimum(dense_rows, dense_cols)],
        qLD_updates=tuple(wp.array(level, dtype=wp.vec3i) for level in levels),
        qLD_all_updates=[entry for level in levels for entry in level],
        qLD_level_offsets=np.r_[0, np.cumsum([len(level) for level in levels])],
    )


def _set_cross_branch_armature(model, tendons, scalar_width):
    """Add tendon couplings without changing body or DOF ancestry.

    The upload model owns the mass layout and tendon Jacobian addresses.
    scalar_width separates articulated DOFs from independent free objects.
    """
    parents = model["dof_parentid"]
    rows = []
    path_start = 0
    # Each pair is unique within one tendon and may overlap other tendons.
    # Ancestral pairs still run through the existing armature kernel.
    for tendon_id, row in enumerate(tendons):
        columns = row[2]
        if row[17]:
            for index, dof in enumerate(columns):
                ancestors = set()
                parent = parents[dof]
                while parent >= 0:
                    ancestors.add(parent)
                    parent = parents[parent]
                for other, ancestor in enumerate(columns[:index]):
                    if ancestor not in ancestors:
                        rows.append((tendon_id, path_start + index, path_start + other, dof, ancestor))
        path_start += len(columns)
    if not rows:
        return

    _set_coupled_sparse_mass_layout(model, {(row[3], row[4]) for row in rows})

    # The coupled articulation must be factored together. Keep independent
    # free-body tiles separate without redefining the kinematic trees.
    tiles = [types.TileSet(adr=wp.array([0], dtype=int), size=scalar_width)]
    if model["nv"] > scalar_width:
        free = np.arange(scalar_width, model["nv"], 6, dtype=np.int32)
        tiles.append(types.TileSet(adr=wp.array(free, dtype=int), size=6))
    model["qM_tiles"] = tuple(tiles)
    model["cross_branch_armature"] = wp.array(np.asarray(rows, np.int32).reshape(-1), dtype=int)


def _site_dof_chain(model, site):
    if site < 0:
        return set()
    owner = model["body_weldid"][model["site_bodyid"][site]]
    if not owner:
        return set()
    dof = int(model["body_dofadr"][owner]) + int(model["body_dofnum"][owner]) - 1
    chain = set()
    while dof >= 0:
        chain.add(dof)
        dof = model["dof_parentid"][dof]
    return chain


def _set_imported_actuators(model, tendons, tendon_actuators, spatial_actuators, *,
                            actuator_acceleration=None):
    """Append authored transmissions to the managed joint actuation arrays."""
    if not (tendon_actuators or spatial_actuators):
        return
    rows = []
    for tendon, gear, ctrl, force, gain, kp, kv, *general in tendon_actuators:
        model["nJmom"] += len(tendons[tendon][2])
        rows.append((types.TrnType.TENDON, tendon, -1, (gear, 0., 0., 0., 0., 0.),
                     ctrl, force, gain, kp, kv, general[0] if general else None,
                     abs(gear) * tendons[tendon][18]))
    body_addresses = []
    nu = model["nu"]
    target_types = {"site": types.TrnType.SITE, "body": types.TrnType.BODY,
                    "joint": types.TrnType.JOINT, "jointinparent": types.TrnType.JOINTINPARENT}
    if actuator_acceleration is None:
        joint_acc = dict(zip(model["actuator_trnid"][:, 0], model["actuator_acc0"], strict=True))
    elif len(actuator_acceleration) != len(spatial_actuators):
        raise ValueError("imported actuator acceleration must match the source actuator rows")
    joint_dofs = np.diff(np.r_[model["jnt_dofadr"], model["nv"]])
    for index, (kind, target, ref, gear, ctrl, force, gain, kp, kv, general) in enumerate(spatial_actuators):
        transmission = target_types[kind]
        acc = 0.
        if transmission == types.TrnType.BODY:
            model["nJmom"] += model["nv"]
            body_addresses.append(nu + len(rows))
        elif transmission == types.TrnType.SITE:
            model["nJmom"] += len(_site_dof_chain(model, target) ^ _site_dof_chain(model, ref))
        else:
            if (ref != -1 or not 0 <= target < len(joint_dofs)
                    or (actuator_acceleration is None and target not in joint_acc)):
                raise ValueError("imported actuator requires a valid joint target")
            model["nJmom"] += int(joint_dofs[target])
            acc = (abs(gear[0]) * joint_acc[target] if actuator_acceleration is None
                   else actuator_acceleration[index])
        rows.append((transmission, target, ref, gear, ctrl, force, gain, kp, kv, general, acc))
    if body_addresses:
        model.update(nacttrnbody=len(body_addresses), actuator_trntype_body_adr=body_addresses)
    (transmissions, targets, references, gears, control_ranges, force_ranges, gains, kp, kv,
     general_rows, acceleration) = zip(*rows, strict=True)
    count = len(rows)
    model["nu"] += count
    unit = np.tile((1., *([0.] * 9)), (count, 1))
    # Motor, position and velocity all use fixed gain with optional affine bias.
    gain_params, bias_params = unit.copy(), np.zeros_like(unit)
    gain_params[:, 0] = gains
    bias_params[:, 1] = np.negative(kp)
    bias_params[:, 2] = np.negative(kv)
    dynamics = np.full(count, int(types.DynType.NONE))
    gain_types = np.full(count, int(types.GainType.FIXED))
    bias_types = np.where((bias_params[:, 1:] != 0.).any(axis=1),
                          int(types.BiasType.AFFINE), int(types.BiasType.NONE))
    activation_address = np.full(count, -1)
    activation_counts = np.zeros(count, dtype=np.int32)
    # 肌肉使用原生可达长度字段归一化力曲线。普通执行器沿用原先的零值。
    length_ranges = np.zeros((count, 2))
    activation_ranges = np.zeros((count, 2))
    activation_limited = np.zeros(count, dtype=bool)
    activation_early = np.zeros(count, dtype=bool)
    na = model.get("na", 0)
    next_address = na
    for i, general in enumerate(general_rows):
        if general is None:
            continue
        dyn, gain, bias, dynprm, gainprm, biasprm, limits, early, *extension = general
        length_range = extension[0] if extension else None
        if length_range is not None:
            length_ranges[i] = length_range
            # 负 force 选择按参考加速度缩放，必须有可用的传动响应。
            if gainprm[2] < 0. and not 0. < acceleration[i] <= np.finfo(np.float32).max:
                raise ValueError("muscle force scaling requires a positive reference acceleration")
        dynamics[i] = int(types.DynType[dyn.upper()])
        gain_types[i] = int(types.GainType[gain.upper()])
        bias_types[i] = int(types.BiasType[bias.upper()])
        unit[i], gain_params[i], bias_params[i] = dynprm, gainprm, biasprm
        # 直流电机按所启用的物理状态分配 0 至 5 个连续槽位。
        width = extension[1] if len(extension) > 1 else int(dynamics[i] != int(types.DynType.NONE))
        if width:
            activation_address[i] = next_address
            activation_counts[i] = width
            next_address += width
        if limits is not None:
            activation_ranges[i] = limits
            activation_limited[i] = True
        activation_early[i] = early
    model["na"] = next_address
    suffix = dict(
        actuator_trntype=np.asarray(transmissions, dtype=np.int32),
        actuator_trnid=np.column_stack((targets, references)),
        actuator_dyntype=dynamics, actuator_actadr=activation_address,
        actuator_gaintype=gain_types, actuator_biastype=bias_types,
        actuator_dynprm=unit, actuator_gainprm=gain_params, actuator_biasprm=bias_params,
        actuator_gear=gears, actuator_acc0=acceleration, actuator_lengthrange=length_ranges,
        actuator_ctrllimited=[bounds is not None for bounds in control_ranges],
        actuator_ctrlrange=[bounds or (0., 0.) for bounds in control_ranges],
        actuator_forcelimited=[bounds is not None for bounds in force_ranges],
        actuator_forcerange=[bounds or (0., 0.) for bounds in force_ranges],
    )
    model.setdefault("actuator_lengthrange", np.zeros((nu, 2)))
    model["actuator_ctrllimited"] = np.zeros(nu, dtype=bool)
    model["actuator_ctrlrange"] = np.zeros((nu, 2))
    if next_address > na:
        suffix.update(
            actuator_actnum=activation_counts,
            actuator_actlimited=activation_limited,
            actuator_actrange=activation_ranges,
            actuator_actearly=activation_early,
        )
        for name in ("actuator_actnum", "actuator_actlimited", "actuator_actrange", "actuator_actearly"):
            rows = suffix[name]
            model.setdefault(name, np.zeros((nu, *rows.shape[1:]), dtype=rows.dtype))
    if nu:
        for name, rows in suffix.items():
            model[name] = np.concatenate((model[name], rows), axis=0)
    else:
        model.update(suffix)


def _set_managed_joint_actuators(model, joint_ids, joints, actuator_acc):
    n = len(joints)
    effort = np.asarray([joint.effort_limit for joint in joints])
    bias = np.zeros((n, 10))
    bias[:, 1:3] = [(-joint.kp, -joint.kd) for joint in joints]
    model.update(
        nu=n, nJmom=n,
        actuator_trntype=np.full(n, int(types.TrnType.JOINT)),
        actuator_trnid=np.column_stack((joint_ids, np.full(n, -1))),
        actuator_dyntype=np.full(n, int(types.DynType.NONE)), actuator_actadr=np.full(n, -1),
        actuator_gaintype=np.full(n, int(types.GainType.FIXED)),
        actuator_biastype=np.full(n, int(types.BiasType.AFFINE)),
        actuator_dynprm=np.tile((1., *([0.] * 9)), (n, 1)),
        actuator_gainprm=np.tile((1., *([0.] * 9)), (n, 1)),
        actuator_biasprm=bias, actuator_gear=np.tile((1., 0., 0., 0., 0., 0.), (n, 1)),
        actuator_acc0=actuator_acc,
        actuator_forcelimited=(effort > 0), actuator_forcerange=np.column_stack((-effort, effort)),
    )


def put_articulated_model(geometries, body_ids, *, base_pose, link_poses, parents, masses,
                          com, inertia, joints, mean_inertia, body_weights, dof_weights,
                          actuator_acc, self_collision, timestep, gravity, free_root=None,
                          integrator="euler", free_objects=(), fixed_bodies=(), mimic=(),
                          excluded_geom_pairs=(), no_self_groups=(), welds=(), connects=(),
                          joint_equalities=(), sites=(), tendons=(), tendon_equalities=(),
                          tendon_actuators=(), spatial_actuators=(), geom_contacts=(), contact_pairs=()):
    """Upload scalar articulations and additional independent free bodies."""
    n = len(joints)
    if len(parents) != n:
        raise ValueError("articulated parents must match the scalar joint count")
    floating = free_root is not None
    free_count = len(free_objects)
    free_start = n + 2
    limited = np.asarray([joint.kind != "continuous" for joint in joints], dtype=bool)
    floating_scalar_count = None
    if floating and fixed_bodies:
        # 由完整 body 树识别真正依赖自由根的标量关节。
        roots = [0]
        floating_joints = []
        for body, row in enumerate(fixed_bodies, 1):
            parent, dof = row[:2]
            if not 0 <= parent < body:
                raise ValueError("fixed body layout requires parent-before-child references")
            roots.append(roots[parent] if parent else body)
            if roots[-1] == 1 and dof >= 0:
                floating_joints.append(dof)
        if floating_joints != list(range(len(floating_joints))):
            raise ValueError("mixed articulated roots require contiguous floating DOFs first")
        floating_scalar_count = len(floating_joints)
    model = _articulated_topology(parents, limited, floating=floating, free_count=free_count,
                                  floating_scalar_count=floating_scalar_count)
    zero = (0., 0., 0.)
    base_mass, base_com, base_inertia, base_iquat = (free_root if floating else (0., zero, zero, _IDENTITY))
    object_fields = _body_fields(free_objects, 0) if free_count else None
    object_mass = () if object_fields is None else object_fields["body_mass"][1:]
    body_mass = np.r_[0., base_mass, masses, object_mass]
    joint_kind = {"prismatic": types.JointType.SLIDE, "revolute": types.JointType.HINGE,
                  "continuous": types.JointType.HINGE}
    # FREE is a joint row and six inertial DOFs. It has no scalar actuator or limit.
    qpos0 = np.r_[(*base_pose[0], *base_pose[1]) if floating else (), np.zeros(n)]
    root_dofs = np.zeros(6 if floating else 0)
    object_dofs = np.zeros(6 * free_count)
    body_position = (zero, base_pose[0], *(pose[0] for pose in link_poses))
    body_rotation = (_IDENTITY, base_pose[1], *(pose[1] for pose in link_poses))
    body_inertia = (zero, base_inertia, *inertia)
    inverse_weights = (np.zeros((n + 2, 2)) if fixed_bodies else
                       np.vstack((np.zeros((1 if floating else 2, 2)), body_weights)))
    if object_fields is not None:
        qpos0 = np.r_[qpos0, object_fields["qpos0"]]
        body_position = (*body_position, *object_fields["body_pos"][1:])
        body_rotation = (*body_rotation, *object_fields["body_quat"][1:])
        body_inertia = (*body_inertia, *object_fields["body_inertia"][1:])
        inverse_weights = np.vstack((inverse_weights, object_fields["body_invweight0"][1:]))
        dof_weights = np.r_[dof_weights, object_fields["dof_invweight0"]]
        mean_inertia = (mean_inertia * (n + len(root_dofs))
                        + object_fields["meaninertia"] * len(object_dofs)) / model["nv"]
    model.update(
        body_pos=body_position, body_quat=body_rotation,
        body_ipos=(zero, base_com, *com, *(body.com for body in free_objects)),
        body_iquat=(_IDENTITY, base_iquat, *(_IDENTITY,) * n,
                    *(body.inertia_rotation for body in free_objects)),
        body_mass=body_mass,
        body_inertia=body_inertia, body_invweight0=inverse_weights,
        qpos0=qpos0, qpos_spring=qpos0, meaninertia=mean_inertia,
        dof_armature=np.r_[root_dofs, [j.armature for j in joints], object_dofs],
        dof_damping=np.r_[root_dofs, [j.damping for j in joints], object_dofs],
        dof_frictionloss=np.r_[root_dofs, [j.frictionloss for j in joints], object_dofs],
        dof_invweight0=dof_weights,
        jnt_type=([int(types.JointType.FREE)] * int(floating)
                  + [int(joint_kind[j.kind]) for j in joints] + [int(types.JointType.FREE)] * free_count),
        jnt_axis=[(0., 0., 1.)] * int(floating) + [j.axis for j in joints] + [(0., 0., 1.)] * free_count,
        jnt_range=([(0., 0.)] * int(floating) + [j.limits if bounded else (0., 0.)
                   for j, bounded in zip(joints, limited, strict=True)] + [(0., 0.)] * free_count),
    )
    if n:
        _set_managed_joint_actuators(model, np.arange(n) + int(floating), joints, actuator_acc)
    specs = [JointConstraint()] * int(floating) + [j.constraint for j in joints]
    compile_constraints(model, specs + [JointConstraint()] * free_count)
    if fixed_bodies:
        _retain_fixed_bodies(model, fixed_bodies, body_weights, floating=floating)
        free_start = len(fixed_bodies) + 1
    subtree_mass = model["body_mass"].copy()
    for body in range(model["nbody"] - 1, 0, -1):
        subtree_mass[model["body_parentid"][body]] += subtree_mass[body]
    geometries = (*geometries, *(shape for body in free_objects for shape in body.collision_geometries()))
    free_geom_ids = np.repeat(np.arange(free_start, model["nbody"], dtype=np.int32),
                              [len(body.collision_geometries()) for body in free_objects])
    body_ids = np.r_[body_ids, free_geom_ids].astype(np.int32)
    if np.any(np.diff(body_ids) < 0):
        raise ValueError("articulated geom ownership must be in native body order")
    counts = np.bincount(body_ids, minlength=model["nbody"])
    starts = np.cumsum(counts) - counts
    model.update(_collision_fields(geometries, body_ids, model["body_weldid"],
                                   parents=model["body_parentid"], self_collision=self_collision,
                                   free_start=free_start, excluded_geom_pairs=excluded_geom_pairs,
                                   no_self_groups=no_self_groups, geom_contacts=geom_contacts,
                                   contact_pairs=contact_pairs))
    model.update(body_geomnum=counts, body_geomadr=np.where(counts, starts, -1),
                 body_subtreemass=subtree_mass)
    if sites:
        bodies, positions, rotations = zip(*sites, strict=True)
        model.update(nsite=len(sites), site_bodyid=bodies, site_pos=positions, site_quat=rotations)
    _set_tendons(model, tendons)
    _set_wrapped_armature(model, tendons)
    _set_cross_branch_armature(model, tendons, n + len(root_dofs))
    _set_imported_actuators(model, tendons, tendon_actuators, spatial_actuators)
    _set_equalities(model, mimic, welds, connects, joint_equalities=joint_equalities,
                    tendon_equalities=tendon_equalities, scalar_joint_offset=int(floating))
    return _upload_model(model, timestep, gravity, integrator)
