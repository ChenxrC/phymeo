"""Kinematic and inverse-dynamics operations for PhyCore query workspaces."""

from phymeo._multibody import cpu_execution_scope, primitive
from phymeo._multibody._src import smooth
from phymeo._multibody._src.smooth import kinematics
from phymeo._multibody._src.types import EqType, JointType

__all__ = ["EqType", "JointType", "cpu_execution_scope", "kinematics",
           "make_kinematic_workspace", "inverse_dynamics"]


def make_kinematic_workspace(compilation, nworld):
    """Allocate a scratch model and data bank on the current TYX device."""
    model = compilation.upload_model(primitive)
    data = compilation.create_initial_bank(primitive, model, nworld=nworld, nconmax=1, njmax=1)
    return model, data


def inverse_dynamics(model, data):
    """Compute rigid-body forces for the accelerations supplied in query data."""
    smooth.kinematics(model, data)
    smooth.com_pos(model, data)
    smooth.com_vel(model, data)
    smooth.rne(model, data, flg_acc=True)
