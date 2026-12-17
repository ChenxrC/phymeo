"""PhyCore 前端临时存储；由单个 Data bank 拥有，不缓存物理状态。"""

import weakref

from tyx.compat import warp as wp


def _layout(model, data):
    """返回固定容量/设备合同；model、data 为已准备的原生描述对象。"""
    from ._src.types import DisableBit

    return (data.nworld, data.naconmax, data.naccdmax, model.nacttrnbody, model.opt.integrator,
            model.has_fluid,
            model.opt.broadphase, data.qpos.device, model.opt.ccd_iterations,
            model.opt.disableflags & (DisableBit.NATIVECCD | DisableBit.MULTICCD),
            model.nmaxpolygon, model.nmaxmeshdeg, id(model.geom_pair_type_count))


class _ExecutionWorkspace:
    """拥有当前 bank 的工作数组和窄相派发计划。"""

    def __init__(self, model, data):
        """在调用方设备/stream 冷分配，失败时不向 Data 发布半成品。"""
        from mujoco_tyx._src.collision_core import create_collision_context

        from ._src.collision_convex import prepare_convex_narrowphase
        from ._src.collision_driver import narrowphase_pairs
        from ._src.collision_primitive import _primitive_launch_plan, prepare_primitive_narrowphase
        from ._src.types import DisableBit, IntegratorType

        self._model = weakref.ref(model)
        self._data = weakref.ref(data)
        self._layout = _layout(model, data)
        # naconmax 已是整批容量，不能再次乘 nworld。empty 不产生初始化任务。
        self.collision = create_collision_context(data.naconmax)
        self.moment_nnz = wp.empty(data.nworld, dtype=int)
        self.body_actuator_contacts = (
            wp.empty((data.nworld, model.nacttrnbody), dtype=int) if model.nacttrnbody else None
        )
        # Retain the actual active tangencies across position and acceleration stages.
        self.wrap_geom_xpos = None
        if getattr(model, "_wrapped_armature_segments", None) is not None:
            self.wrap_geom_xpos = wp.empty((data.nworld, model.nwrap), dtype=wp.spatial_vector)
        # CPU RK4 保存该 bank 的步首状态与加权和，避免每步分配整批数组。
        self.rk4 = None
        self.euler_damp = None
        self.fluid_applied = None
        if not wp.get_device().is_cuda and model.has_fluid:
            self.fluid_applied = wp.empty((data.nworld, model.nbody), dtype=wp.spatial_vector)
        if not wp.get_device().is_cuda and model.opt.integrator == IntegratorType.RK4:
            self.rk4 = (
                wp.empty_like(data.qpos), wp.empty_like(data.qvel),
                wp.empty_like(data.qvel), wp.empty_like(data.qacc),
                wp.empty_like(data.act) if model.na else None,
                wp.empty_like(data.act_dot) if model.na else None,
            )
        if (not wp.get_device().is_cuda and model.opt.integrator == IntegratorType.EULER
                and not model.opt.disableflags & (DisableBit.EULERDAMP | DisableBit.DAMPER)):
            # 阻尼修正使用积分专用质量矩阵，原始 qM/LD 仍由约束求解器持有。
            self.euler_damp = (
                wp.empty_like(data.qacc), wp.empty_like(data.qvel), wp.empty_like(data.qM),
                wp.empty_like(data.qLD) if model.is_sparse else wp.empty(data.qLD.shape, dtype=wp.float64),
                wp.empty_like(data.qLDiagInv) if model.is_sparse else wp.empty(data.qacc.shape, dtype=wp.float64),
                wp.zeros(data.nworld, dtype=bool),
            )
        self.narrowphase_pairs = narrowphase_pairs(model)
        if data.naconmax:
            self.convex_plan = prepare_convex_narrowphase(
                model, data, self.collision, self.narrowphase_pairs[0]
            )
        else:
            self.convex_plan = (None, ())
        # The CPU route is fixed by topology. The live pair count remains a kernel input.
        self.primitive_cpu_plan = (
            _primitive_launch_plan(model, data, self.collision, self.narrowphase_pairs[1])
            if data.naconmax and wp.get_device().is_cpu else None
        )
        self.primitive_command = None
        self.surface_command = None
        if data.naconmax and wp.get_device().is_cuda:
            self.primitive_command = prepare_primitive_narrowphase(
                model, data, self.collision, self.narrowphase_pairs[1]
            )
        prepare_surface = getattr(model, "_surface_contacts", None)
        if data.naconmax and prepare_surface is not None:
            self.surface_command = prepare_surface(model, data)


def get_workspace(model, data):
    """借用已准备工作区；未准备返回 None，错绑或合同变化拒绝继续。

    model/data 是本次调用的原生对象；返回值不转移所有权。常规调用只做常数级
    identity、容量和设备检查，不重建/分配，不访问设备数组内容。
    """
    workspace = getattr(data, "_execution_workspace", None)
    if workspace is None:
        return None
    if workspace._model() is not model or workspace._data() is not data:
        raise ValueError("prepared workspace belongs to another Model/Data")
    if workspace._layout != _layout(model, data) or data.qpos.device != wp.get_device():
        raise ValueError("prepared workspace layout/device changed; create a new Data binding")
    return workspace


def prepare_workspace(model, data):
    """为一份原生 Data 准备可复用存储，返回该 Data 持有的工作区。

    必须在 model/data 与调用方当前设备一致时、首次执行或捕获前调用。同合同
    重复调用不分配；已准备对象的模型/容量/设备变化报错，不热路径自动重建。
    两个 bank 必须分别调用；关闭时由原 Data/Host 生命周期自然释放数组。
    """
    previous = get_workspace(model, data)
    if previous is not None:
        return previous
    if data.qpos.device != wp.get_device():
        raise ValueError("workspace preparation requires the Data device scope")
    # 局部构造成功后才发布；不改变 Data 的任何求解字段或原生描述符。
    workspace = _ExecutionWorkspace(model, data)
    if getattr(model, "_native_dense_order", False):
        from ._src.constraint_order import prepare_order

        data._native_row_order = prepare_order(model, data)
    data._execution_workspace = workspace
    return workspace
