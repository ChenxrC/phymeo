# Copyright 2025 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
# 改编自锁定 _src/smooth.py 的 rne_postconstraint 调度；算子正文不变。
# 本地改动：预分配输出/计数、显式保留求解前速度和设备/布局准入。
"""保留求解时刻输入的后约束测量计划；复用锁定 frontend 的 RNE 算子。"""

from copy import copy

from tyx.compat import warp as wp


class PostConstraintWorkspace:
    """拥有共享测量 scratch，不拥有或写入原生物理 bank。

    model 是已准备的 PhyCore Model；banks 是同模型、同设备、同容量的 Data 序列。
    一个实例的各 bank 必须在同一 canonical stream 顺序执行，调用方负责完成后
    释放。capture_velocity 在积分前保留 qvel；evaluate 使用同一子步的派生结果。
    这不是第二次 forward/solve，也不改变输入 Data 的 cacc/cfrc 字段。
    """

    contract_version = 1

    def __init__(self, model, banks):
        """冷分配测量存储；model/banks 的类型与所有权见类合同，无返回值。

        banks 必须非空且保持相同布局，当前设备须等于 Data 设备，否则抛 ValueError。
        分配可能抛出内存错误；此阶段不提交物理计算，不保留半成品到原 Data。
        """
        if not banks:
            raise ValueError("postconstraint workspace requires at least one Data bank")
        first = banks[0]
        if first.qvel.device != wp.get_device():
            raise ValueError('postconstraint preparation requires the Data device scope')
        shape = (first.nworld, first.naconmax, first.njmax, first.qvel.shape, first.qvel.device)
        if any((b.nworld, b.naconmax, b.njmax, b.qvel.shape, b.qvel.device) != shape for b in banks):
            raise ValueError("postconstraint banks require identical layout/device")
        # Resolve the optional operators before capture, only for measurements.
        from ._src import smooth

        self._smooth = smooth
        self.model, self.banks = model, tuple(banks)
        self.layout = (model.nbody, model.neq, shape)
        # 普通资源准备，只发生在创建时；RNE 的三个输出共用一份 scratch。
        self.qvel = wp.empty_like(first.qvel)
        self.cacc = wp.empty_like(first.cacc)
        self.cfrc_ext = wp.empty_like(first.cfrc_ext)
        self.cfrc_int = wp.empty_like(first.cfrc_int)
        self.equality_counts = (
            (wp.empty(first.nworld, dtype=int), wp.empty(first.nworld, dtype=int))
            if model.neq else ()
        )
        # 描述符浅拷贝只借用原始输入；所有可写测量输出指向本计划 scratch。
        self.inputs = []
        for bank in self.banks:
            data = copy(bank)
            data.qvel = self.qvel
            data.cacc, data.cfrc_ext, data.cfrc_int = self.cacc, self.cfrc_ext, self.cfrc_int
            self.inputs.append(data)

    def capture_velocity(self, index):
        """在当前 stream 复制求解前速度；index 是 [0,len(banks)) 内 int，无返回值。"""
        self._require(index)
        wp.copy(self.qvel, self.banks[index].qvel)

    def _require(self, index):
        """校验 int bank 下标、布局和设备，失效时抛 ValueError，无返回值。

        第一类：常规 capture/evaluate 的 O(1) 准入；不扫描数组或同步设备。
        owner 数组替换必须由调用方重新准备，不在热路径逐数组重复核对指针。
        """
        if type(index) is not int or not 0 <= index < len(self.banks):
            raise ValueError('postconstraint bank index is invalid')
        data = self.banks[index]
        shape = (data.nworld, data.naconmax, data.njmax, data.qvel.shape, data.qvel.device)
        if (self.model.nbody, self.model.neq, shape) != self.layout or data.qvel.device != wp.get_device():
            raise ValueError('postconstraint layout/device changed; prepare new bindings')

    def evaluate(self, index):
        """在当前 stream 提交 RNE 算子，无返回值或完成等待。

        index 是 [0,len(banks)) 内 int；速度快照和该 bank 的 qacc/几何必须来自
        同一求值。输出写入本计划 scratch；下一次 evaluate 会覆盖，调用方先消费。
        """
        self._require(index)
        smooth = self._smooth
        m, d = self.model, self.inputs[index]
        # 与锁定 smooth.rne_postconstraint 的算子顺序一致，只有存储由冷准备提供。
        wp.launch(smooth._cfrc_ext, dim=(d.nworld, m.nbody),
                  inputs=[m.body_rootid, d.xfrc_applied, d.xipos, d.subtree_com],
                  outputs=[d.cfrc_ext])
        if m.neq:
            ne_connect, ne_weld = self.equality_counts
            ne_connect.zero_()
            ne_weld.zero_()
            wp.launch(smooth._count_equality_constraints, dim=(d.nworld, d.njmax),
                      inputs=[m.eq_type, d.ne, d.efc.type, d.efc.id],
                      outputs=[ne_connect, ne_weld])
            wp.launch(smooth._cfrc_ext_equality, dim=(d.nworld, m.neq),
                      inputs=[m.body_rootid, m.site_bodyid, m.site_pos, m.eq_obj1id,
                              m.eq_obj2id, m.eq_objtype, m.eq_data, d.xpos, d.xmat,
                              d.subtree_com, d.efc.id, d.efc.force, ne_connect, ne_weld],
                      outputs=[d.cfrc_ext])
        # 使用已有接触力反投影算子，没有第二次接触响应或求解器迭代。
        wp.launch(smooth._cfrc_ext_contact, dim=(d.naconmax,),
                  inputs=[m.opt.cone, m.body_rootid, m.geom_bodyid, d.subtree_com,
                          d.contact.pos, d.contact.frame, d.contact.friction,
                          d.contact.dim, d.contact.geom, d.contact.efc_address,
                          d.contact.worldid, d.efc.force, d.njmax, d.nacon],
                  outputs=[d.cfrc_ext])
        smooth._rne_cacc_world(m, d)
        smooth._rne_cacc_forward(m, d, flg_acc=True)
        smooth._rne_cfrc(m, d, flg_cfrc_ext=True)
        smooth._rne_cfrc_backward(m, d)

    @property
    def allocated_bytes(self):
        """本计划实际拥有的设备字节数，不重复统计借用的原生 bank。"""
        return sum(array.capacity
                   for array in (self.qvel, self.cacc, self.cfrc_ext, self.cfrc_int,
                                 *self.equality_counts))
