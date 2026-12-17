"""自主模型的有限三角表面接触。数据留在 PhyCore 当前 bank。"""

from dataclasses import dataclass

import numpy as np
from tyx.compat import warp as wp

from mujoco_tyx._src.collision_core import contact_params, write_contact
from mujoco_tyx._src.math import make_frame
from mujoco_tyx._src.warp_util import device_function

from ._native_mesh import Mesh
from ._src.types import vec5


@dataclass(frozen=True, eq=False)
class TriangleMesh(Mesh):
    """精确三角面输入。基类的凸面数组为空，原始面仍保留在原生描述符中。"""

    def __init__(self, vertices, triangles):
        points = np.array(vertices, np.float32, copy=True)
        indices = np.asarray(triangles)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("triangle mesh requires finite FP32 vertices")
        if (indices.ndim != 2 or indices.shape[1] != 3 or not len(indices)
                or indices.dtype.kind not in "iu" or indices.min() < 0 or indices.max() >= len(points)):
            raise ValueError("triangle mesh requires valid vertex indices")
        indices = np.array(indices, np.int32, copy=True)
        a, b, c = points[indices].astype(np.float64).transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        if np.any(area <= np.finfo(np.float32).tiny):
            raise ValueError("triangle mesh contains a degenerate face")
        points.setflags(write=False)
        indices.setflags(write=False)
        super().__init__(points, indices, (), ())


def _convex_features(geom):
    """返回凸体本地顶点、面法向和边方向，解析图元不需要这些数据。"""
    if geom.kind in ("sphere", "capsule", "cylinder", "ellipsoid"):
        return (), (), ()
    if geom.kind == "box":
        from itertools import product

        points = np.asarray(tuple(product((-1., 1.), repeat=3))) * geom.size
        # 正负轴产生同一组投影区间，所以只保存每组的一条轴。
        return points, np.eye(3), np.eye(3)
    if geom.kind == "mesh" and not isinstance(geom.mesh, TriangleMesh):
        mesh = geom.mesh
        edges = {tuple(sorted((i, j))) for face in mesh.polygons
                 for i, j in zip(face, (*face[1:], face[0]), strict=True)}
        directions = [mesh.vertices[j] - mesh.vertices[i] for i, j in sorted(edges)]
        return mesh.vertices, mesh.normals, directions
    raise NotImplementedError(f"finite triangle mesh contact with {geom.kind} is not qualified")


class _CpuSurfaceCommand:
    def __init__(self, dimensions, inputs, outputs):
        self.dimensions = dimensions
        self.inputs = inputs
        self.outputs = outputs

    def launch(self, *, stream):
        wp.launch(_append, self.dimensions, inputs=self.inputs, outputs=self.outputs, stream=stream)


def prepare_surface_inputs(geometries, pairs, explicit_pair_ids):
    """上传模型级有限面数据，返回供两个 bank 借用的命令准备函数。"""
    rows, faces, vertices, normals, edges = [], [], [], [], []
    surface_ranges, convex_ranges = {}, {}
    for first, second in pairs:
        surface, target = int(first), int(second)
        if not isinstance(geometries[surface].mesh, TriangleMesh):
            surface, target = target, surface
        if surface not in surface_ranges:
            mesh = geometries[surface].mesh
            surface_ranges[surface] = (len(faces), len(faces) + len(mesh.triangles))
            # 逐面引用原顶点，渲染与原生描述符继续持有未展开的原网格。
            faces.extend(mesh.vertices[mesh.triangles])
        if target not in convex_ranges:
            points, axes, directions = _convex_features(geometries[target])
            convex_ranges[target] = (len(vertices), len(vertices) + len(points),
                                     len(normals), len(normals) + len(axes),
                                     len(edges), len(edges) + len(directions))
            vertices.extend(points)
            normals.extend(axes)
            edges.extend(directions)
        # 几何 ID 和各数据区间之后保存解析查询类型。尺寸由原生模型提供。
        kind = {"capsule": 1, "cylinder": 2, "ellipsoid": 3}.get(geometries[target].kind, 0)
        rows.append((surface, target, *surface_ranges[surface], *convex_ranges[target], kind))

    rows_gpu = wp.array(np.asarray(rows, dtype=np.int32), dtype=int, ndim=2)
    pairs_gpu = wp.array(np.asarray([row[:2] for row in rows], dtype=np.int32), dtype=wp.vec2i)
    pair_ids = wp.array(np.column_stack((explicit_pair_ids, np.full(len(rows), -1, np.int32))),
                        dtype=wp.vec2i)
    faces_gpu = wp.array(np.asarray(faces, dtype=np.float32).reshape(-1, 3), dtype=wp.vec3)
    feature_gpu = tuple(wp.array(np.asarray(values, dtype=np.float32).reshape(-1, 3), dtype=wp.vec3)
                        for values in (vertices, normals, edges))

    def prepare(m, d):
        # Data bank 自有输出，模型级输入由两个 bank 的命令共享。
        out = d.contact
        dimensions = (d.nworld, len(rows))
        inputs = [
            rows_gpu, pairs_gpu, pair_ids, faces_gpu, *feature_gpu, m.geom_size,
            m.geom_rbound, d.geom_xpos, d.geom_xmat, m.geom_condim, m.geom_priority,
            m.geom_solmix, m.geom_solref, m.geom_solimp, m.geom_friction, m.geom_margin,
            m.geom_gap, m.pair_dim, m.pair_solref, m.pair_solreffriction, m.pair_solimp,
            m.pair_margin, m.pair_gap, m.pair_friction, d.naconmax,
        ]
        outputs = [
            out.dist, out.pos, out.frame, out.includemargin, out.friction, out.solref,
            out.solreffriction, out.solimp, out.dim, out.geom, out.efc_address, out.worldid,
            out.type, out.geomcollisionid, d.nacon,
        ]
        if wp.get_device().is_cpu:
            return _CpuSurfaceCommand(dimensions, inputs, outputs)
        return wp.launch(_append, dimensions, inputs=inputs, outputs=outputs,
                         record_cmd=True, specialize_array_shapes=False)

    return prepare


@device_function
def _nearest_edge(p: wp.vec3, a: wp.vec3, b: wp.vec3) -> wp.vec3:
    """投影到闭线段，包含端点。"""
    edge = b - a
    t = wp.clamp(wp.dot(p - a, edge) / wp.dot(edge, edge), 0., 1.)
    return a + edge * t


@device_function
def _nearest_triangle(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, n: wp.vec3) -> wp.vec3:
    """投影位于有限三角域内时用面内见证，否则选最近线段。"""
    point = p - n * wp.dot(n, p - a)
    if (wp.dot(n, wp.cross(b - a, point - a)) >= 0.
        and wp.dot(n, wp.cross(c - b, point - b)) >= 0.
        and wp.dot(n, wp.cross(a - c, point - c)) >= 0.):
        return point
    x = _nearest_edge(p, a, b)
    y = _nearest_edge(p, b, c)
    z = _nearest_edge(p, c, a)
    if wp.length_sq(p - y) < wp.length_sq(p - x):
        x = y
    if wp.length_sq(p - z) < wp.length_sq(p - x):
        x = z
    return x


@device_function
def _axis_gap(axis: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3,
              vertices: wp.array[wp.vec3], start: int, stop: int) -> tuple[float, wp.vec3]:
    """计算两个区间的最大有符号距离及作用在凸体上的法向。"""
    lo = wp.dot(vertices[start], axis)
    hi = lo
    for idx in range(start + 1, stop):
        val = wp.dot(vertices[idx], axis)
        lo = wp.min(lo, val)
        hi = wp.max(hi, val)
    av, bv, cv = wp.dot(a, axis), wp.dot(b, axis), wp.dot(c, axis)
    neg = wp.min(av, wp.min(bv, cv)) - hi
    pos = lo - wp.max(av, wp.max(bv, cv))
    if pos >= neg:
        return pos, axis
    return neg, -axis


@device_function
def _convex_gap(a: wp.vec3, b: wp.vec3, c: wp.vec3, n: wp.vec3, margin: float,
                vertices: wp.array[wp.vec3], normals: wp.array[wp.vec3], edges: wp.array[wp.vec3],
                rows: wp.array2d[int], row: int) -> tuple[float, wp.vec3]:
    """用三角面法线、凸面法线和边叉积完成分离轴查询。"""
    start, stop = rows[row, 4], rows[row, 5]
    depth, direction = _axis_gap(n, a, b, c, vertices, start, stop)
    for k in range(rows[row, 6], rows[row, 7]):
        if depth >= margin:
            break
        gap, axis = _axis_gap(normals[k], a, b, c, vertices, start, stop)
        if gap > depth:
            depth, direction = gap, axis
    for k in range(rows[row, 8], rows[row, 9]):
        if depth >= margin:
            break
        # 三条真实边对应三组候选轴。平行边没有额外的分离轴。
        edge = wp.normalize(edges[k])
        for i in range(3):
            side = b - a
            if i == 1:
                side = c - b
            if i == 2:
                side = a - c
            axis = wp.cross(edge, wp.normalize(side))
            if wp.length_sq(axis) > 1.e-12:
                gap, unit = _axis_gap(wp.normalize(axis), a, b, c, vertices, start, stop)
                if gap > depth:
                    depth, direction = gap, unit
    return depth, direction


@device_function
def _capsule_contact(a: wp.vec3, b: wp.vec3, c: wp.vec3, radius: float,
                     half_length: float) -> tuple[float, wp.vec3, wp.vec3]:
    """在胶囊局部空间查询轴段与有限三角面的最近见证。"""
    n = wp.normalize(wp.cross(b - a, c - a))
    start = wp.vec3(0., 0., -half_length)
    end = wp.vec3(0., 0., half_length)
    axis = wp.vec3(0., 0., 1.)
    candidate = _nearest_triangle(start, a, b, c, n)
    segment, surface = start, candidate
    best = wp.length_sq(start - candidate)
    candidate = _nearest_triangle(end, a, b, c, n)
    dist = wp.length_sq(end - candidate)
    if dist < best:
        segment, surface, best = end, candidate, dist
    # 有限面内的轴段穿越，以及每条边的端点和内部见证。
    plane = wp.dot(n, a)
    if wp.abs(n[2]) > 0.:
        z = plane / n[2]
        if z >= -half_length and z <= half_length:
            hit = axis * z
            if (wp.dot(n, wp.cross(b - a, hit - a)) >= 0.
                and wp.dot(n, wp.cross(c - b, hit - b)) >= 0.
                and wp.dot(n, wp.cross(a - c, hit - c)) >= 0.):
                segment, surface, best = hit, hit, 0.
    for i in range(3):
        origin, other = a, b
        if i == 1:
            origin, other = b, c
        if i == 2:
            origin, other = c, a
        axis_point = axis * wp.clamp(origin[2], -half_length, half_length)
        dist = wp.length_sq(axis_point - origin)
        if dist < best:
            segment, surface, best = axis_point, origin, dist
        # 求边的 xy 投影到局部轴的最近点，检查两参数均落在各自线段上。
        edge = other - origin
        projected_sq = edge[0] * edge[0] + edge[1] * edge[1]
        if projected_sq > 0.:
            t = -(origin[0] * edge[0] + origin[1] * edge[1]) / projected_sq
            if t > 0. and t < 1.:
                candidate = origin + edge * t
                if wp.abs(candidate[2]) <= half_length:
                    axis_point = axis * candidate[2]
                    dist = wp.length_sq(axis_point - candidate)
                    if dist < best:
                        segment, surface, best = axis_point, candidate, dist
    d = wp.sqrt(best)
    # 接触法向由面指向胶囊。零间距时选择轴段中心所在侧。
    normal = n
    if plane > 0.:
        normal = -n
    if d > 0.:
        normal = (segment - surface) / d
    return d - radius, normal, (surface + segment - radius * normal) * .5


@device_function
def _cylinder_distance(p: wp.vec3, radius: float, half_height: float) -> float:
    """局部点 p 到 Z 轴实心圆柱的有符号距离，负值表示位于体内。"""
    radial = wp.sqrt(p[0] * p[0] + p[1] * p[1]) - radius
    axial = wp.abs(p[2]) - half_height
    outside = wp.vec2(wp.max(radial, 0.), wp.max(axial, 0.))
    return wp.length(outside) + wp.min(wp.max(radial, axial), 0.)


@device_function
def _cylinder_edge(a: wp.vec3, b: wp.vec3, radius: float, half_height: float) -> wp.vec3:
    """沿真实三角边 a–b 最小化圆柱距离，返回有限边上的见证点。"""
    # 圆柱有符号距离沿线段为凸函数。等值区间常见于平行端盖的边，
    # 初始见证选最靠轴的点，保留平坦区间内距圆柱中心更近的接触点。
    edge = b - a
    xy = wp.vec2(edge[0], edge[1])
    point = _nearest_edge(wp.vec3(0.), a, b)
    if wp.length_sq(xy) > 0.:
        t = wp.clamp(-wp.dot(wp.vec2(a[0], a[1]), xy) / wp.length_sq(xy), 0., 1.)
        point = a + t * edge
    best = _cylinder_distance(point, radius, half_height)
    lo, hi = float(0.), float(1.)
    # 区间收缩后的绝对误差与边长成比例。提前退出也覆盖很长的网格边。
    for _ in range(48):
        t1 = lo + (hi - lo) / 3.
        t2 = hi - (hi - lo) / 3.
        if t1 == lo or t2 == hi or t1 == t2:
            break
        p1, p2 = a + t1 * edge, a + t2 * edge
        d1 = _cylinder_distance(p1, radius, half_height)
        d2 = _cylinder_distance(p2, radius, half_height)
        if d1 < best:
            point, best = p1, d1
        if d2 < best:
            point, best = p2, d2
        if d1 < d2:
            hi = t2
        else:
            lo = t1

    # 端点也参与比较，令三角顶点接触保留精确的原网格坐标。
    if _cylinder_distance(a, radius, half_height) < best:
        point, best = a, _cylinder_distance(a, radius, half_height)
    if _cylinder_distance(b, radius, half_height) < best:
        point = b
    return point


@device_function
def _cylinder_contact(a: wp.vec3, b: wp.vec3, c: wp.vec3, radius: float,
                      half_height: float, margin: float) -> tuple[float, wp.vec3, wp.vec3]:
    """查询局部圆柱与原三角面，返回距离、面到圆柱的法向及见证中点。"""
    n = wp.normalize(wp.cross(b - a, c - a))
    # 先用包围球排除无关面；只用原三角面的最近点，保留边界形状。
    nearest = _nearest_triangle(wp.vec3(0.), a, b, c, n)
    if wp.length(nearest) >= wp.sqrt(radius * radius + half_height * half_height) + margin:
        return margin, n, nearest
    direction = n
    if wp.dot(a, n) > 0.:
        direction = -n

    # 圆柱对平面的支持点。坐标变换的 FP32 舍入会使平行端盖的径向
    # 分量接近零，不能将它放大成任意一个边缘点并产生虚假力矩。
    radial = wp.vec3(direction[0], direction[1], 0.)
    support = wp.vec3(0.)
    if wp.length_sq(radial) > 1.e-12:
        support = -radius * wp.normalize(radial)
    if direction[2] > 1.e-6:
        support[2] = -half_height
    elif direction[2] < -1.e-6:
        support[2] = half_height
    gap = wp.dot(support - a, direction)
    if gap >= margin:
        return margin, direction, nearest
    projected = support - gap * direction
    point = _nearest_triangle(projected, a, b, c, n)
    error = 1.e-6 * (radius + half_height)
    if (wp.length_sq(point - projected) <= error * error
        and _cylinder_distance(point, radius, half_height) <= wp.max(gap, 0.) + error):
        return gap, direction, (point + support) * .5

    # 倾斜且深度较大时，正交投影可能越过对侧的圆柱边界。
    # 支持点到圆柱中心的交点在实体内，可补充面内见证。
    if gap < 0.:
        fraction = wp.dot(a, direction) / wp.dot(support, direction)
        crossing = support * fraction
        point = _nearest_triangle(crossing, a, b, c, n)
        if wp.length_sq(point - crossing) <= error * error:
            return gap, direction, point + direction * gap * .5

    # 面内无支持点时，逐条真实边查询；最近的圆柱表面决定接触方向。
    best = margin
    for i in range(3):
        start, end = a, b
        if i == 1:
            start, end = b, c
        if i == 2:
            start, end = c, a
        candidate = _cylinder_edge(start, end, radius, half_height)
        distance = _cylinder_distance(candidate, radius, half_height)
        if distance < best:
            point, best = candidate, distance
    if best >= margin:
        return margin, direction, point

    length = wp.sqrt(point[0] * point[0] + point[1] * point[1])
    side = wp.vec3(0.)
    if length > 0.:
        side = wp.vec3(-point[0], -point[1], 0.) / length
    cap = wp.vec3(0., 0., -1.)
    if point[2] < 0.:
        cap = -cap
    dr, dz = length - radius, wp.abs(point[2]) - half_height
    if dr > 0. and dz > 0.:
        direction = wp.normalize(dr * side + dz * cap)
    elif dz >= dr:
        direction = cap
    elif length > 0.:
        direction = side
    return best, direction, point + direction * best * .5


@device_function
def _ellipsoid_witness(a: wp.vec3, b: wp.vec3, c: wp.vec3, squared: wp.vec3,
                       multiplier: float) -> tuple[wp.vec3, wp.vec3]:
    weight = squared + wp.vec3(multiplier)
    scale = wp.vec3(wp.sqrt(weight[0]), wp.sqrt(weight[1]), wp.sqrt(weight[2]))
    sa, sb, sc = wp.cw_div(a, scale), wp.cw_div(b, scale), wp.cw_div(c, scale)
    n = wp.normalize(wp.cross(sb - sa, sc - sa))
    point = wp.cw_mul(_nearest_triangle(wp.vec3(0.), sa, sb, sc, n), scale)
    return point, wp.cw_div(point, weight)


@device_function
def _ellipsoid_contact(a: wp.vec3, b: wp.vec3, c: wp.vec3,
                       radii: wp.vec3) -> tuple[float, wp.vec3, wp.vec3]:
    """用椭球局部三角顶点 a/b/c 和正半轴 radii 查询有限面。

    返回沿接触法向的有符号间距（米）、面到椭球的单位法向和见证中点。
    """
    # 单位球空间的最近点可以判定相交，但非均匀缩放不保持欧氏间距。
    sa, sb, sc = wp.cw_div(a, radii), wp.cw_div(b, radii), wp.cw_div(c, radii)
    n = wp.normalize(wp.cross(sb - sa, sc - sa))
    witness = _nearest_triangle(wp.vec3(0.), sa, sb, sc, n)
    length = wp.length(witness)
    squared = wp.cw_mul(radii, radii)
    lo, hi = float(0.), float(0.)
    if length > 1.:
        hi = wp.max(radii[0], wp.max(radii[1], radii[2])) * wp.length(wp.cw_mul(witness, radii))
    elif length > 0. and length < 1.:
        # 穿透对应负乘子。在 r²+λ 正定的区间内，三角面点 q 的最近
        # 椭球表面点是 x=r²*q/(r²+λ)。以 q 为心、|x-q| 为半径的球
        # 包含于椭球，沿该法向移出同样的距离又恰好相切，故深度为最短平移。
        pole = -wp.min(squared[0], wp.min(squared[1], squared[2]))
        trial = pole * .5
        for _ in range(32):
            trial_point, trial_gradient = _ellipsoid_witness(a, b, c, squared, trial)
            if wp.length_sq(wp.cw_mul(radii, trial_gradient)) >= 1.:
                lo = trial
                break
            hi = trial
            trial = (trial + pole) * .5
            if trial == pole or trial == hi:
                break
    if lo < hi:
        # 两侧共用物理空间见证，二分过程中允许最近特征在面、边、顶点间切换。
        point = wp.cw_mul(witness, radii)
        gradient = wp.cw_div(point, squared)
        multiplier = float(0.)
        for _ in range(48):
            multiplier = (lo + hi) * .5
            point, gradient = _ellipsoid_witness(a, b, c, squared, multiplier)
            residual = wp.length_sq(wp.cw_mul(radii, gradient))
            if residual == 1. or multiplier == lo or multiplier == hi:
                break
            if residual > 1.:
                lo = multiplier
            else:
                hi = multiplier
        delta = multiplier * gradient
        return multiplier * wp.length(gradient), -wp.normalize(gradient), point - .5 * delta

    # 中心截面等深穿透可能没有正定区间内的根；保留其原有支持法向。
    unit = -n
    if length > 0.:
        unit = witness / length
    # 点按半轴缩放回物理空间，法向则按逆转置变换。
    surface_point = wp.cw_mul(witness, radii)
    support = wp.cw_mul(unit, radii)
    normal = -wp.normalize(wp.cw_div(unit, radii))
    return wp.dot(support - surface_point, normal), normal, (support + surface_point) * .5


@device_function
def _face_contact(a: wp.vec3, b: wp.vec3, c: wp.vec3, radius: float, margin: float,
                  vertices: wp.array[wp.vec3], normals: wp.array[wp.vec3], edges: wp.array[wp.vec3],
                  rows: wp.array2d[int], row: int) -> tuple[float, wp.vec3, wp.vec3]:
    """对球返回解析见证，对凸体返回分离轴与面内见证。坐标均为凸体局部。"""
    n = wp.normalize(wp.cross(b - a, c - a))
    point = _nearest_triangle(wp.vec3(0.), a, b, c, n)
    distance = wp.length(point)
    if distance >= radius + margin:
        return margin, n, point
    start, stop = rows[row, 4], rows[row, 5]
    if start == stop:
        normal = n
        if distance > 0.:
            normal = -point / distance
        return distance - radius, normal, (point - normal * radius) * .5

    gap, normal = _convex_gap(a, b, c, n, margin, vertices, normals, edges, rows, row)
    if gap >= margin:
        return margin, normal, point
    # 同一支持面的多个顶点取中心，避免平面接触始终偏到任意一个角。
    support = wp.dot(vertices[start], normal)
    for k in range(start + 1, stop):
        support = wp.min(support, wp.dot(vertices[k], normal))
    witness = wp.vec3(0.)
    count = float(0.)
    for k in range(start, stop):
        if wp.dot(vertices[k], normal) <= support + 1.e-6 * radius:
            witness = witness + vertices[k]
            count = count + 1.
    witness = witness / count
    point = _nearest_triangle(witness, a, b, c, n)
    return gap, normal, point - normal * gap * .5


@wp.kernel
def _append(
    rows: wp.array2d[int], pairs: wp.array[wp.vec2i], pair_ids: wp.array[wp.vec2i],
    faces: wp.array[wp.vec3], vertices: wp.array[wp.vec3], normals: wp.array[wp.vec3],
    edges: wp.array[wp.vec3], geom_size: wp.array2d[wp.vec3], rbound: wp.array2d[float],
    xpos: wp.array2d[wp.vec3], xmat: wp.array2d[wp.mat33],
    geom_condim: wp.array[int], geom_priority: wp.array[int], geom_solmix: wp.array2d[float],
    geom_solref: wp.array2d[wp.vec2], geom_solimp: wp.array2d[vec5],
    geom_friction: wp.array2d[wp.vec3], geom_margin: wp.array2d[float], geom_gap: wp.array2d[float],
    pair_dim: wp.array[int], pair_solref: wp.array2d[wp.vec2],
    pair_solreffriction: wp.array2d[wp.vec2], pair_solimp: wp.array2d[vec5],
    pair_margin: wp.array2d[float], pair_gap: wp.array2d[float], pair_friction: wp.array2d[vec5],
    capacity: int, dist_out: wp.array[float], pos_out: wp.array[wp.vec3],
    frame_out: wp.array[wp.mat33], margin_out: wp.array[float], friction_out: wp.array[vec5],
    solref_out: wp.array[wp.vec2], solreffriction_out: wp.array[wp.vec2],
    solimp_out: wp.array[vec5], dim_out: wp.array[int], geom_out: wp.array[wp.vec2i],
    address_out: wp.array2d[int], world_out: wp.array[int], type_out: wp.array[int],
    collision_out: wp.array[int], count_out: wp.array[int],
):
    """每个世界和几何对输出一个最深见证。复用原生模型的接触参数。"""
    world, row = wp.tid()
    surface, target = rows[row, 0], rows[row, 1]
    geoms, margin, gap, dim, friction, ref, ref_friction, imp = contact_params(
        geom_condim, geom_priority, geom_solmix, geom_solref, geom_solimp, geom_friction,
        geom_margin, geom_gap, pair_dim, pair_solref, pair_solreffriction, pair_solimp, pair_margin,
        pair_gap, pair_friction, pairs, pair_ids, row, world,
    )
    to_local = wp.transpose(xmat[world, target])
    rotation = to_local * xmat[world, surface]
    offset = to_local * (xpos[world, surface] - xpos[world, target])
    best = margin
    point = wp.vec3(0.)
    normal = wp.vec3(0.)
    radius = rbound[world % rbound.shape[0], target]
    kind = rows[row, 10]
    size = geom_size[world % geom_size.shape[0], target]
    for f in range(rows[row, 2], rows[row, 3]):
        a = rotation * faces[f * 3] + offset
        b = rotation * faces[f * 3 + 1] + offset
        c = rotation * faces[f * 3 + 2] + offset
        if kind == 1:
            dist, direction, hit = _capsule_contact(a, b, c, size[0], size[1])
        elif kind == 2:
            dist, direction, hit = _cylinder_contact(a, b, c, size[0], size[1], margin)
        elif kind == 3:
            dist, direction, hit = _ellipsoid_contact(a, b, c, size)
        else:
            dist, direction, hit = _face_contact(a, b, c, radius, margin,
                                                 vertices, normals, edges, rows, row)
        if dist < best:
            best, point, normal = dist, hit, direction
    if best < margin:
        rot = xmat[world, target]
        write_contact(
            capacity, 0, best, xpos[world, target] + rot * point, make_frame(rot * normal),
            margin, gap, dim, friction, ref, ref_friction, imp, geoms, pair_ids[row], world,
            dist_out, pos_out, frame_out, margin_out, friction_out, solref_out, solreffriction_out,
            solimp_out, dim_out, geom_out, address_out, world_out, type_out, collision_out, count_out,
        )
