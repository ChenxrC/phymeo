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



import dataclasses


from tyx.compat import warp as wp


from phymeo._multibody._src import types


@dataclasses.dataclass
class SolverContext:
  """Workspace arrays for constraint solver."""

  linesearch_rows: int
  Jaref: wp.array2d[float]
  search_dot: wp.array[float]
  gauss: wp.array[float]
  cost: wp.array[float]
  prev_cost: wp.array[float]
  done: wp.array[bool]
  grad: wp.array2d[float]
  grad_dot: wp.array[float]
  Mgrad: wp.array2d[float]
  search: wp.array2d[float]
  mv: wp.array2d[float]
  jv: wp.array2d[float]
  quad: wp.array2d[wp.vec3]
  quad_gauss: wp.array[wp.vec3]
  alpha: wp.array[float]
  prev_grad: wp.array2d[float]
  prev_Mgrad: wp.array2d[float]
  beta: wp.array[float]
  h: wp.array3d[float]
  hfactor: wp.array3d
  cpu_solution: wp.array2d[wp.float64] | None
  # Incremental Hessian update (Newton only)
  changed_efc_ids: wp.array2d[int]
  changed_efc_count: wp.array[int]


@wp.func
def _add_sparse_row_force(
  worldid: int, efcid: int,
  efc_J_rownnz_in: wp.array2d[int], efc_J_rowadr_in: wp.array2d[int],
  efc_J_colind_in: wp.array3d[int], efc_J_in: wp.array3d[float],
  efc_force_in: wp.array2d[float], qfrc_constraint_out: wp.array2d[float],
):
  """Accumulate one solved constraint row into generalized force for its world."""
  force = efc_force_in[worldid, efcid]
  rownnz = efc_J_rownnz_in[worldid, efcid]
  rowadr = efc_J_rowadr_in[worldid, efcid]
  for i in range(rownnz):
    sparseid = rowadr + i
    colind = efc_J_colind_in[worldid, 0, sparseid]
    efc_J = efc_J_in[worldid, 0, sparseid]
    wp.atomic_add(qfrc_constraint_out[worldid], colind, efc_J * force)


@wp.kernel
def _publish_sparse_constraint_force(
  nefc: wp.array[int], rownnz: wp.array2d[int], rowadr: wp.array2d[int],
  columns: wp.array3d[int], jacobian: wp.array3d[float], force: wp.array2d[float],
  generalized: wp.array2d[float],
):
  """Publish all solved rows, including worlds that already converged."""
  world, row = wp.tid()
  if row < nefc[world]:
    _add_sparse_row_force(world, row, rownnz, rowadr, columns, jacobian, force, generalized)


def publish_sparse_constraint_force(d: types.Data):
  """Restore J.T @ efc.force from the final sparse rows of a solved Data bank."""
  d.qfrc_constraint.zero_()
  wp.launch(
    _publish_sparse_constraint_force, dim=(d.nworld, d.njmax),
    inputs=[d.nefc, d.efc.J_rownnz, d.efc.J_rowadr, d.efc.J_colind, d.efc.J, d.efc.force],
    outputs=[d.qfrc_constraint],
  )
