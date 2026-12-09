"""球和圆柱绕行时的路径长度二阶导数。"""

from tyx.compat import warp as wp

from phymeo._multibody.workspace import get_workspace
from .types import MJ_MAXVAL, MJ_MINVAL


@wp.func
def _straight_curvature(delta: wp.vec3, rate: wp.vec3) -> float:
    """Second derivative of a distance with constant relative velocity."""
    length = wp.length(delta)
    if length <= MJ_MINVAL:
        return 0.0
    slope = wp.dot(delta, rate) / length
    return (wp.dot(rate, rate) - slope * slope) / length


@wp.func
def _tangent_terms(point: wp.vec3, rate: wp.vec3, radius: float):
    """For h(r)=sqrt(r²-R²)-R acos(R/r), return leg length, h', h'' in time."""
    r = wp.length(point)
    radial = wp.dot(point, rate) / r
    leg = wp.sqrt(r * r - radius * radius)
    second = (wp.dot(rate, rate) - radial * radial) / r
    return leg, leg * radial / r, leg * second / r + radius * radius * radial * radial / (r * r * leg)


@wp.func
def _unit_motion(point: wp.vec3, rate: wp.vec3):
    """Return the endpoint direction and its first two time derivatives."""
    radius = wp.length(point)
    unit = point / radius
    speed = wp.dot(unit, rate)
    du = (rate - speed * unit) / radius
    ddu = -(unit * wp.dot(du, du) + 2.0 * speed * du / radius)
    return unit, du, ddu


@wp.func
def _sphere_curvature(p: wp.vec3, q: wp.vec3, vp: wp.vec3, vq: wp.vec3,
                      first: wp.vec3, radius: float) -> float:
    """Differentiate the active tangent branch on the sphere."""
    u, du, ddu = _unit_motion(p, vp)
    v, dv, ddv = _unit_motion(q, vq)
    cross = wp.cross(u, v)
    dc = wp.cross(du, v) + wp.cross(u, dv)
    ddc = wp.cross(ddu, v) + 2.0 * wp.cross(du, dv) + wp.cross(u, ddv)
    sine = wp.length(cross)
    cosine = wp.dot(u, v)
    direction = wp.cross(p, first)
    normal = wp.normalize(direction)
    # At collinear endpoints use the plane chosen by the actual tangency.
    angle_second = cosine * wp.dot(normal, ddc)
    if sine > MJ_MINVAL:
        normal = cross / sine
        ds = wp.dot(normal, dc)
        dds = wp.dot(normal, ddc) + (wp.dot(dc, dc) - ds * ds) / sine
        dcos = wp.dot(ddu, v) + 2.0 * wp.dot(du, dv) + wp.dot(u, ddv)
        sign = wp.where(wp.dot(normal, direction) < 0.0, -1.0, 1.0)
        angle_second = sign * (cosine * dds - sine * dcos)
    _, _, d2p = _tangent_terms(p, vp, radius)
    _, _, d2q = _tangent_terms(q, vq, radius)
    return d2p + d2q + radius * angle_second


@wp.func
def _cylinder_curvature(p: wp.vec3, q: wp.vec3, vp: wp.vec3, vq: wp.vec3,
                        first: wp.vec3, last: wp.vec3, radius: float) -> float:
    """Differentiate the unrolled path, including its axial separation."""
    rp, rq = wp.vec3(p[0], p[1], 0.0), wp.vec3(q[0], q[1], 0.0)
    dp, dq = wp.vec3(vp[0], vp[1], 0.0), wp.vec3(vq[0], vq[1], 0.0)
    a, z = wp.vec3(first[0], first[1], 0.0), wp.vec3(last[0], last[1], 0.0)
    sign = wp.where(wp.cross(rp, a)[2] < 0.0, -1.0, 1.0)
    arc = wp.atan2(sign * wp.cross(a, z)[2], wp.dot(a, z))
    if arc < 0.0:
        arc += 6.283185307179586
    leg0, slope0, curvature0 = _tangent_terms(rp, dp, radius)
    leg1, slope1, curvature1 = _tangent_terms(rq, dq, radius)
    p_rate = wp.cross(rp, dp)[2] / wp.dot(rp, rp)
    q_rate = wp.cross(rq, dq)[2] / wp.dot(rq, rq)
    p_second = -2.0 * p_rate * wp.dot(rp, dp) / wp.dot(rp, rp)
    q_second = -2.0 * q_rate * wp.dot(rq, dq) / wp.dot(rq, rq)
    flat = leg0 + leg1 + radius * arc
    slope = slope0 + slope1 + sign * radius * (q_rate - p_rate)
    curvature = curvature0 + curvature1 + sign * radius * (q_second - p_second)
    height, height_rate = q[2] - p[2], vq[2] - vp[2]
    length = wp.sqrt(flat * flat + height * height)
    spatial_rate = (flat * slope + height * height_rate) / length
    return (flat * curvature + slope * slope + height_rate * height_rate
            - spatial_rate * spatial_rate) / length


@wp.func
def _length_hessian(direction: wp.vec3, length: float, vector: wp.vec3) -> wp.vec3:
    """把距离 Hessian 作用到向量上。direction 为单位方向，length 为正的距离。"""
    return (vector - direction * wp.dot(direction, vector)) / length


@wp.func
def _radial(vector: wp.vec3) -> wp.vec3:
    """移除圆柱轴向分量，保留局部 XY 分量。"""
    return wp.vec3(vector[0], vector[1], 0.0)


@wp.func
def _inside_curvature(p: wp.vec3, q: wp.vec3, vp: wp.vec3, vq: wp.vec3,
                      ap: wp.vec3, aq: wp.vec3, contact: wp.vec3, cylinder: int) -> float:
    """计算内部引导分支的长度二阶导数。

    p/q、vp/vq、ap/aq 分别为障碍物局部坐标系内两个端点的位置、速度和加速度。
    contact 是原有绕行算法求得的共同表面点。cylinder 非零时在横截面
    求接触点运动，再恢复三维路径的轴向长度变化。
    """
    dp, dq = p - contact, q - contact
    v0, v1, a0, a1 = vp, vq, ap, aq
    point = contact
    if cylinder:
        dp, dq, point = _radial(dp), _radial(dq), _radial(point)
        v0, v1, a0, a1 = _radial(v0), _radial(v1), _radial(a0), _radial(a1)
    l0, l1 = wp.length(dp), wp.length(dq)
    radius = wp.length(point)
    if l0 <= MJ_MINVAL or l1 <= MJ_MINVAL or radius <= MJ_MINVAL:
        return 0.0
    d0, d1, normal = dp / l0, dq / l1, point / radius
    h0 = _length_hessian(d0, l0, v0)
    h1 = _length_hessian(d1, l1, v1)
    curvature = wp.dot(v0, h0) + wp.dot(v1, h1) + wp.dot(d0, a0) + wp.dot(d1, a1)

    # 最短路径的共同点在表面滑动。隐式求导其切向驻点条件，
    # 从固定接触点的曲率扣除混合 Hessian 项 bᵀ K⁻¹ b。
    axis = wp.vec3(0.0, 0.0, 1.0)
    if wp.abs(normal[2]) > 0.8:
        axis = wp.vec3(0.0, 1.0, 0.0)
    tangent = wp.normalize(wp.cross(axis, normal))
    shift = wp.dot(d0 + d1, normal) / radius
    ht = _length_hessian(d0, l0, tangent) + _length_hessian(d1, l1, tangent)
    k00 = wp.dot(tangent, ht) + shift
    b0 = wp.dot(tangent, h0 + h1)
    if cylinder:
        if k00 > MJ_MINVAL:
            curvature -= b0 * b0 / k00
        # 圆柱的驻点只优化平面路径。三维长度还随两端轴向高差变化。
        flat = l0 + l1
        flat_rate = wp.dot(d0, v0) + wp.dot(d1, v1)
        height, height_rate, height_acc = q[2] - p[2], vq[2] - vp[2], aq[2] - ap[2]
        length = wp.sqrt(flat * flat + height * height)
        rate = (flat * flat_rate + height * height_rate) / length
        curvature = (flat * curvature + flat_rate * flat_rate + height * height_acc
                     + height_rate * height_rate - rate * rate) / length
    else:
        tangent2 = wp.cross(normal, tangent)
        ht2 = _length_hessian(d0, l0, tangent2) + _length_hessian(d1, l1, tangent2)
        k11 = wp.dot(tangent2, ht2) + shift
        k01 = wp.dot(tangent2, ht)
        b1 = wp.dot(tangent2, h0 + h1)
        det = k00 * k11 - k01 * k01
        if det > MJ_MINVAL and k00 > MJ_MINVAL:
            curvature -= (k11 * b0 * b0 - 2.0 * k01 * b0 * b1 + k00 * b1 * b1) / det
    return curvature


@wp.func
def _relative_motion(position: wp.vec3, relative_velocity: wp.vec3,
                     relative_acceleration: wp.vec3, angular: wp.vec3,
                     angular_acceleration: wp.vec3):
    """返回障碍物坐标系内端点的速度和加速度。

    输入均在障碍物坐标系表达。position 是端点相对障碍物中心的位置，
    relative_velocity 和 relative_acceleration 是端点与中心的世界运动差，
    angular 和 angular_acceleration 是障碍物角速度和角加速度。
    """
    velocity = relative_velocity - wp.cross(angular, position)
    # 两次求导 Rᵀ(p-c)，保留坐标系转动与相对运动的耦合。
    acceleration = (relative_acceleration - 2.0 * wp.cross(angular, velocity)
                    - wp.cross(angular_acceleration, position)
                    - wp.cross(angular, wp.cross(angular, position)))
    return velocity, acceleration


@wp.func
def _site_motion(offset: wp.vec3, velocity: wp.spatial_vector, acceleration: wp.spatial_vector,
                 world_acceleration: wp.vec3):
    """将质心系空间运动转换为站点的世界速度及广义加速度为零时的加速度。

    offset 是站点相对其树质心的位置。velocity 和 acceleration 来自速度阶段的
    cvel、cacc。world_acceleration 是该 world 的 cacc 根行，含逆动力学重力项。
    返回站点的 (速度, 仅由当前广义速度引起的加速度)。
    """
    angular = wp.spatial_top(velocity)
    linear = wp.spatial_bottom(velocity) + wp.cross(angular, offset)
    point_acceleration = (wp.spatial_bottom(acceleration) - world_acceleration
                          + wp.cross(wp.spatial_top(acceleration), offset) + wp.cross(angular, linear))
    return linear, point_acceleration


@wp.kernel
def _wrapped_bias(
    segments: wp.array[int], site_body: wp.array[int], geom_body: wp.array[int], body_root: wp.array[int],
    site_pos: wp.array2d[wp.vec3], geom_pos: wp.array2d[wp.vec3],
    geom_mat: wp.array2d[wp.mat33], geom_size: wp.array2d[wp.vec3],
    tangencies: wp.array2d[wp.spatial_vector], cvel: wp.array2d[wp.spatial_vector],
    cacc: wp.array2d[wp.spatial_vector], subtree_com: wp.array2d[wp.vec3],
    scale: wp.array[float], wrap_prm: wp.array[float], armature: wp.array2d[float],
    adr: wp.array[int], nnz: wp.array[int], columns: wp.array[int],
    jacobian: wp.array2d[float], bias: wp.array2d[float],
):
    """Accumulate m Jᵀ (d²length/dt²) for segments after the native cutoff."""
    world, segment = wp.tid()
    row = segment * 7
    tendon, first, last = segments[row], segments[row + 1], segments[row + 2]
    geom, slot, cylinder = segments[row + 3], segments[row + 4], segments[row + 5]
    path_address = segments[row + 6]
    p, q = site_pos[world, first], site_pos[world, last]
    first_body, last_body = site_body[first], site_body[last]
    world_acceleration = wp.spatial_bottom(cacc[world, 0])
    vp, ap = _site_motion(p - subtree_com[world, body_root[first_body]], cvel[world, first_body],
                          cacc[world, first_body], world_acceleration)
    vq, aq = _site_motion(q - subtree_com[world, body_root[last_body]], cvel[world, last_body],
                          cacc[world, last_body], world_acceleration)
    curvature = float(0.0)
    wrapped = False
    if geom >= 0:
        points = tangencies[world, slot]
        contact = wp.spatial_top(points)
        if wp.length(contact) < MJ_MAXVAL:
            wrapped = True
            exit_point = wp.spatial_bottom(points)
            center = geom_pos[world, geom]
            rotation = wp.transpose(geom_mat[world, geom])
            rp, rq = rotation @ (p - center), rotation @ (q - center)
            # 使用与切点一致的障碍物局部坐标。中心和两个站点都可随关节运动。
            owner = geom_body[geom]
            geom_vel, geom_acc = cvel[world, owner], cacc[world, owner]
            vc, ac = _site_motion(center - subtree_com[world, body_root[owner]],
                                  geom_vel, geom_acc, world_acceleration)
            omega = rotation @ wp.spatial_top(geom_vel)
            alpha = rotation @ wp.spatial_top(geom_acc)
            v0, a0 = _relative_motion(rp, rotation @ (vp - vc), rotation @ (ap - ac), omega, alpha)
            v1, a1 = _relative_motion(rq, rotation @ (vq - vc), rotation @ (aq - ac), omega, alpha)
            t0 = rotation @ (contact - center)
            t1 = rotation @ (exit_point - center)
            radius = geom_size[world % geom_size.shape[0], geom][0]
            inside = False
            side_id = int(wp.round(wrap_prm[path_address]))
            if side_id >= 0:
                # 原有绕行以引导点离中心的三维距离选择分支，圆柱也采用同一规则。
                inside = wp.length(rotation @ (site_pos[world, side_id] - center)) < radius
            if inside:
                curvature = _inside_curvature(rp, rq, v0, v1, a0, a1, t0, cylinder)
            else:
                if cylinder:
                    curvature = _cylinder_curvature(rp, rq, v0, v1, t0, t1, radius)
                else:
                    curvature = _sphere_curvature(rp, rq, v0, v1, t0, radius)
                # 外部绕行的端点梯度为指向端点的单位切线。
                curvature += wp.dot(wp.normalize(rp - t0), a0) + wp.dot(wp.normalize(rq - t1), a1)
    if not wrapped:
        curvature = _straight_curvature(q - p, vq - vp)
        curvature += wp.dot(wp.normalize(q - p), aq - ap)
    factor = curvature * scale[path_address] * armature[world % armature.shape[0], tendon]
    start = adr[tendon]
    for index in range(nnz[tendon]):
        offset = start + index
        wp.atomic_add(bias[world], columns[offset], factor * jacobian[world, offset])


def add_wrapped_bias(model, data):
    """Add missing wrap bias for the same Model/Data bank as native forward."""
    segments = model._wrapped_armature_segments
    wp.launch(
        _wrapped_bias, dim=(data.nworld, segments.shape[0] // 7),
        inputs=[segments, model.site_bodyid, model.geom_bodyid, model.body_rootid,
                data.site_xpos, data.geom_xpos, data.geom_xmat, model.geom_size,
                get_workspace(model, data).wrap_geom_xpos, data.cvel, data.cacc, data.subtree_com,
                model.wrap_pulley_scale, model.wrap_prm, model.tendon_armature, model.ten_J_rowadr, model.ten_J_rownnz,
                model.ten_J_colind, data.ten_J],
        outputs=[data.qfrc_bias],
    )
