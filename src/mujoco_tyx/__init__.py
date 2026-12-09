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

"""Public API for MJWarp."""

__version__ = "3.8.0.3+tyx.1"

# isort: off
from mujoco_tyx._src.forward import step as step
from mujoco_tyx._src.types import Model as Model
from mujoco_tyx._src.types import Data as Data
# isort: on


from mujoco_tyx._src.collision_driver import collision as collision
from mujoco_tyx._src.collision_driver import nxn_broadphase as nxn_broadphase
from mujoco_tyx._src.collision_driver import sap_broadphase as sap_broadphase
from mujoco_tyx._src.collision_primitive import primitive_narrowphase as primitive_narrowphase
from mujoco_tyx._src.collision_sdf import sdf_narrowphase as sdf_narrowphase
from mujoco_tyx._src.constraint import make_constraint as make_constraint
from mujoco_tyx._src.derivative import deriv_smooth_vel as deriv_smooth_vel
from mujoco_tyx._src.forward import euler as euler
from mujoco_tyx._src.forward import forward as forward
from mujoco_tyx._src.forward import fwd_acceleration as fwd_acceleration
from mujoco_tyx._src.forward import fwd_actuation as fwd_actuation
from mujoco_tyx._src.forward import fwd_position as fwd_position
from mujoco_tyx._src.forward import fwd_velocity as fwd_velocity
from mujoco_tyx._src.forward import implicit as implicit
from mujoco_tyx._src.forward import rungekutta4 as rungekutta4
from mujoco_tyx._src.forward import step1 as step1
from mujoco_tyx._src.forward import step2 as step2
from mujoco_tyx._src.inverse import inverse as inverse
from mujoco_tyx._src.island import island as island
from mujoco_tyx._src.passive import passive as passive
from mujoco_tyx._src.ray import ray as ray
from mujoco_tyx._src.ray import rays as rays
from mujoco_tyx._src.sensor import energy_pos as energy_pos
from mujoco_tyx._src.sensor import energy_vel as energy_vel
from mujoco_tyx._src.sensor import sensor_acc as sensor_acc
from mujoco_tyx._src.sensor import sensor_pos as sensor_pos
from mujoco_tyx._src.sensor import sensor_vel as sensor_vel
from mujoco_tyx._src.smooth import camlight as camlight
from mujoco_tyx._src.smooth import com_pos as com_pos
from mujoco_tyx._src.smooth import com_vel as com_vel
from mujoco_tyx._src.smooth import crb as crb
from mujoco_tyx._src.smooth import factor_m as factor_m
from mujoco_tyx._src.smooth import flex as flex
from mujoco_tyx._src.smooth import kinematics as kinematics
from mujoco_tyx._src.smooth import rne as rne
from mujoco_tyx._src.smooth import rne_postconstraint as rne_postconstraint
from mujoco_tyx._src.smooth import solve_m as solve_m
from mujoco_tyx._src.smooth import subtree_vel as subtree_vel
from mujoco_tyx._src.smooth import tendon as tendon
from mujoco_tyx._src.smooth import transmission as transmission
from mujoco_tyx._src.reset import reset_data as reset_data
from mujoco_tyx._src.solver import solve as solve
from mujoco_tyx._src.support import contact_force as contact_force
from mujoco_tyx._src.support import get_state as get_state
from mujoco_tyx._src.support import jac as jac
from mujoco_tyx._src.support import mul_m as mul_m
from mujoco_tyx._src.support import set_state as set_state
from mujoco_tyx._src.support import xfrc_accumulate as xfrc_accumulate
from mujoco_tyx._src.types import BiasType as BiasType
from mujoco_tyx._src.types import BroadphaseFilter as BroadphaseFilter
from mujoco_tyx._src.types import BroadphaseType as BroadphaseType
from mujoco_tyx._src.types import Callback as Callback
from mujoco_tyx._src.types import ConeType as ConeType
from mujoco_tyx._src.types import Constraint as Constraint
from mujoco_tyx._src.types import Contact as Contact
from mujoco_tyx._src.types import DisableBit as DisableBit
from mujoco_tyx._src.types import DynType as DynType
from mujoco_tyx._src.types import EnableBit as EnableBit
from mujoco_tyx._src.types import GainType as GainType
from mujoco_tyx._src.types import GeomType as GeomType
from mujoco_tyx._src.types import IntegratorType as IntegratorType
from mujoco_tyx._src.types import JointType as JointType
from mujoco_tyx._src.types import ObjType as ObjType
from mujoco_tyx._src.types import Option as Option
from mujoco_tyx._src.types import RenderContext as RenderContext
from mujoco_tyx._src.types import SolverType as SolverType
from mujoco_tyx._src.types import State as State
from mujoco_tyx._src.types import Statistic as Statistic
from mujoco_tyx._src.types import TrnType as TrnType

from .fixed_model import prepare_fixed_model as prepare_fixed_model


# These compatibility utilities consume native MuJoCo objects. Import them on
# demand so the dynamics kernels can also consume independently prepared data.
_NATIVE_EXPORTS = {
    "render": "render",
    "refit_bvh": "bvh",
    "create_render_context": "io",
    "get_data_into": "io",
    "make_data": "io",
    "put_data": "io",
    "put_model": "io",
    "set_const": "io",
    "set_const_0": "io",
    "set_const_fixed": "io",
    "set_length_range": "io",
    "get_depth": "render_util",
    "get_rgb": "render_util",
    "get_segmentation": "render_util",
}


def __getattr__(name):
    if name not in _NATIVE_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module = import_module(f".{_NATIVE_EXPORTS[name]}", f"{__name__}._src")
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(globals().keys() | _NATIVE_EXPORTS.keys())


__all__ = [name for name in __dir__() if not name.startswith("_")]
