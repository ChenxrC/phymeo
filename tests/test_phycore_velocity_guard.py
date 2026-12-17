"""The scalar guard uses native DOF offsets and preserves the exact threshold."""
import unittest
from types import SimpleNamespace

import numpy as np
import tyx as tx

from phymeo.backends._phycore_validation import PreparedValidation


class VelocityGuard(unittest.TestCase):
    def test_fused_finite_check_preserves_each_field_bit_and_unequal_lengths(self):
        with tx.use_device("cuda:0"):
            stream = tx.CudaStream()
            try:
                with tx.use_stream(stream):
                    names = (*PreparedValidation.finite_fields, "act")
                    values = {name: np.zeros(i + 1, np.float32) for i, name in enumerate(names)}
                    fields = {name: tx.Array(value, device="cuda:0") for name, value in values.items()}
                    counters = {name: tx.zeros(1, tx.i32, device="cuda:0")
                                for name in ("nacon", "ncollision", "nefc")}
                    bank = SimpleNamespace(**fields, **counters, naconmax=1, njmax=1)
                    guard = PreparedValidation([bank, bank], "cuda:0")
                    for name in names:
                        values[name][-1] = np.nan
                        fields[name].assign(values[name], stream=stream)
                        guard.clear(stream)
                        guard.enqueue(0, stream)
                        with self.assertRaisesRegex(RuntimeError, f"non-finite PhyCore {name};"):
                            guard.read(stream)
                        values[name][-1] = 0
                        fields[name].assign(values[name], stream=stream)
            finally:
                stream.close()

    def test_guard_rejects_post_step_values_and_graph_reuses_flags(self):
        limits = np.asarray([2., 4.], np.float32) * np.float32(1.05)
        value = np.asarray([[9., limits[0], -limits[1]],
                            [9., -limits[0], limits[1]]], np.float32)
        with tx.use_device("cuda:0"):
            stream = tx.CudaStream()
            try:
                with tx.use_stream(stream):
                    first, second = [tx.Array(value, device="cuda:0") for _ in range(2)]
                    empty = tx.empty(0, tx.f32, device="cuda:0")
                    counter = tx.zeros(1, tx.i32, device="cuda:0")
                    fields = dict.fromkeys((*PreparedValidation.finite_fields, "act"), empty)
                    fields.update(naconmax=1, njmax=1, nacon=counter, ncollision=counter, nefc=counter)
                    banks = [SimpleNamespace(**(fields | {"qvel": qvel})) for qvel in (first, second)]
                    guard = PreparedValidation(banks, "cuda:0")
                    guard.prepare_joint_velocity_limits(
                        banks,
                        1, limits, "cuda:0", stream
                    )
                    guard.enqueue_joint_velocity(0, stream)
                    guard.read(stream)
                    graph = tx.Graph(stream=stream, mode="cuda_stream")
                    try:
                        with graph:
                            guard.enqueue_joint_velocity(1, stream)
                        edited = value.copy()
                        edited[1, 2] = np.nextafter(limits[1], np.float32(np.inf))
                        second.assign(tx.Array(edited, device="cuda:0"), stream=stream)
                        graph.replay()
                        with self.assertRaisesRegex(RuntimeError, "joint velocity limit exceeded"):
                            guard.read(stream)
                        guard.clear(stream)
                        guard.enqueue_joint_velocity(0, stream)
                        guard.read(stream)
                    finally:
                        graph.destroy()
            finally:
                stream.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
