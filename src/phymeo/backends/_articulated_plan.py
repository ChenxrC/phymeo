"""Bind dynamic kinematics and contact operators to the two PhyCore banks."""
import numpy as np

from .._multibody.motion import update_motion
from . import _articulated_contact as ops


class MotionPlan:
    def __init__(self, rt, body, groups, alloc, empty):
        model = self.model = rt._model
        self.nodes = body.count
        self.points = alloc(np.concatenate([s[1] for s in body.shapes.values()]))
        self.xyz = empty(self.points.shape)
        self.owners = alloc(np.asarray([next(i for i, group in enumerate(groups) if group[3] == g)
                                       for g, shape in body.shapes.items() for _ in shape[1]], np.int32))
        self.shapes = alloc(np.asarray([(g, body.shapes[g][2], *body.shapes[g][3])
                                       for _, _, _, g, *_ in groups], np.int32))
        self.radius = alloc(np.asarray([body.shapes[group[3]][4] for group in groups], np.float64))
        nv = model.nv
        self.lower = empty((nv, nv))
        if model.is_sparse:
            i = model.qM_fullm_i.numpy(stream=rt._stream)
            j = model.qM_fullm_j.numpy(stream=rt._stream)
            indices = np.full((nv, nv), -1, np.int32)
            indices[i, j] = indices[j, i] = np.arange(len(i))
        else:
            stride = rt._banks[0].qM.shape[2]
            indices = np.arange(nv)[:, None]*stride + np.arange(nv)
        self.addresses = alloc(indices.astype(np.int32))
        # Compile outside capture. Only scratch on the unaccepted bank is touched.
        update_motion(model, rt._banks[1-rt.active_bank])

    def commands(self, bank, bind, dims, packet, status, start, end, pairs, raw,
                 live, ids, hits, jac, predict, query):
        import tyx as tx

        def motion(stream):
            update_motion(self.model, bank)

        nv = self.model.nv
        d = 3*len(live)
        axes, com = bank.cdof.storage, bank.subtree_com.storage
        factor = bind(ops.factor, nv, d, bank.qM.flatten().storage, self.addresses,
                      bank.qfrc_bias.storage, self.lower, packet, status)
        inverse = bind(ops.solve_columns, nv, d, self.lower, packet)
        sweep = bind(ops.sweep, len(self.points), nv, self.nodes, d, dims,
                     self.points, self.owners, self.shapes, axes, com, bank.geom_xpos.storage,
                     bank.geom_xmat.view(tx.f32).flatten().storage, packet, self.xyz, start, end)
        witnesses = bind(ops.witnesses, len(live), nv, self.nodes, d, status, live, pairs, raw,
                         self.shapes, self.radius, axes, com, self.xyz, packet, ids, hits, jac)
        return motion, factor, inverse, predict, sweep, *query, witnesses
