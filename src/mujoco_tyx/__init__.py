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

# Model preparation and editor FK use individual submodules. Import each public
# implementation on first access so they do not also initialize forward dynamics.
_EXPORT_MODULES = {
    "BiasType": "._src.types",
    "BroadphaseFilter": "._src.types",
    "BroadphaseType": "._src.types",
    "Callback": "._src.types",
    "ConeType": "._src.types",
    "Constraint": "._src.types",
    "Contact": "._src.types",
    "Data": "._src.types",
    "DisableBit": "._src.types",
    "DynType": "._src.types",
    "EnableBit": "._src.types",
    "GainType": "._src.types",
    "GeomType": "._src.types",
    "IntegratorType": "._src.types",
    "JointType": "._src.types",
    "Model": "._src.types",
    "ObjType": "._src.types",
    "Option": "._src.types",
    "RenderContext": "._src.types",
    "SolverType": "._src.types",
    "State": "._src.types",
    "Statistic": "._src.types",
    "TrnType": "._src.types",
    "camlight": "._src.smooth",
    "collision": "._src.collision_driver",
    "com_pos": "._src.smooth",
    "com_vel": "._src.smooth",
    "contact_force": "._src.support",
    "crb": "._src.smooth",
    "create_render_context": "._src.io",
    "deriv_smooth_vel": "._src.derivative",
    "energy_pos": "._src.sensor",
    "energy_vel": "._src.sensor",
    "euler": "._src.forward",
    "factor_m": "._src.smooth",
    "fixed_model": ".fixed_model",
    "flex": "._src.smooth",
    "forward": "._src.forward",
    "fwd_acceleration": "._src.forward",
    "fwd_actuation": "._src.forward",
    "fwd_position": "._src.forward",
    "fwd_velocity": "._src.forward",
    "get_data_into": "._src.io",
    "get_depth": "._src.render_util",
    "get_rgb": "._src.render_util",
    "get_segmentation": "._src.render_util",
    "get_state": "._src.support",
    "implicit": "._src.forward",
    "inverse": "._src.inverse",
    "island": "._src.island",
    "jac": "._src.support",
    "kinematics": "._src.smooth",
    "make_constraint": "._src.constraint",
    "make_data": "._src.io",
    "mul_m": "._src.support",
    "nxn_broadphase": "._src.collision_driver",
    "passive": "._src.passive",
    "prepare_fixed_model": ".fixed_model",
    "primitive_narrowphase": "._src.collision_primitive",
    "put_data": "._src.io",
    "put_model": "._src.io",
    "ray": "._src.ray",
    "rays": "._src.ray",
    "refit_bvh": "._src.bvh",
    "render": "._src.render",
    "reset_data": "._src.reset",
    "rne": "._src.smooth",
    "rne_postconstraint": "._src.smooth",
    "rungekutta4": "._src.forward",
    "sap_broadphase": "._src.collision_driver",
    "sdf_narrowphase": "._src.collision_sdf",
    "sensor_acc": "._src.sensor",
    "sensor_pos": "._src.sensor",
    "sensor_vel": "._src.sensor",
    "set_const": "._src.io",
    "set_const_0": "._src.io",
    "set_const_fixed": "._src.io",
    "set_length_range": "._src.io",
    "set_state": "._src.support",
    "solve": "._src.solver",
    "solve_m": "._src.smooth",
    "step": "._src.forward",
    "step1": "._src.forward",
    "step2": "._src.forward",
    "subtree_vel": "._src.smooth",
    "tendon": "._src.smooth",
    "transmission": "._src.smooth",
    "xfrc_accumulate": "._src.support",
}


def __getattr__(name):
    from importlib import import_module

    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name, __name__)
    value = module if name == "fixed_model" else getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(globals().keys() | _EXPORT_MODULES.keys())


__all__ = sorted(_EXPORT_MODULES)
