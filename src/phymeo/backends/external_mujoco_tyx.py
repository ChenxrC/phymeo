"""MuJoCo algorithms compiled by TYX, using Phymeo's resident GPU transaction."""

from ._mujoco_gpu import _MuJoCoGpuSolver


class MuJoCoTyxSolver(_MuJoCoGpuSolver):
    """Load the dedicated TYX port and warm up its own step before graph capture."""

    _backend = "mujoco-tyx"
    _signature = "mujoco-tyx-integration-v1"

    @staticmethod
    def _load_engine():
        import mujoco_tyx

        return mujoco_tyx, getattr(mujoco_tyx, "prepare_fixed_model", None)
