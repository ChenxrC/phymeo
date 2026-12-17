"""Authored MJCF actuator transmissions and activation parameters."""

from dataclasses import dataclass, replace

import numpy as np

from ..actuation.backends.mjcf import (
    JOINT_TRANSMISSIONS,
    NativeGeneralActuation,
    NativeTargetActuator,
    NativeTendonActuator,
)
from ._robot_xml import _attributes, _child, _children, _name, _numbers


@dataclass(frozen=True)
class JointMotorSpec:
    """Unit transmission on one URDF joint. Forces are N for slides, N m for hinges."""

    name: str
    joint: str
    force_range: tuple[float, float]
    control_range: tuple[float, float] | None = None

    def __post_init__(self):
        for value in (self.name, self.joint):
            if not isinstance(value, str) or not value.strip() or "::" in value:
                raise ValueError("motor name and local joint must be nonempty unscoped names")
        for key in ("force_range", "control_range"):
            bounds = getattr(self, key)
            if bounds is None and key == "control_range":
                continue
            if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                    or any(type(v) not in (int, float) or abs(v) > float(np.finfo(np.float32).max)
                           for v in bounds)):
                raise ValueError(f"{self.name}: {key} requires two finite FP32 numbers")
            lo, hi = map(float, np.asarray(bounds, dtype=np.float32))
            if not (lo <= 0 <= hi and lo < hi):
                raise ValueError(f"{self.name}: {key} must be increasing and include zero in FP32")
            object.__setattr__(self, key, (lo, hi))


def urdf_joint_motors(asset, names, followers, supplied):
    """Disable implicit PD only on the axes owned by explicit direct motors."""
    from .native_assembly import NativeJointInput

    rows, targets, labels = [], set(), set()
    aliases = dict(asset.joint_aliases)
    valid = set(names)
    for spec in asset.joint_motors:
        if not isinstance(spec, JointMotorSpec):
            raise TypeError("joint_motors requires JointMotorSpec entries")
        joint = aliases.get(spec.joint, spec.joint)
        if joint not in valid or joint in followers:
            raise ValueError(f"{spec.name}: {spec.joint} must be an independent scalar URDF joint")
        if joint in targets or spec.name in labels:
            raise ValueError(f"{spec.name}: duplicate motor name or joint {joint}")
        targets.add(joint)
        labels.add(spec.name)
        base = supplied.get(joint, NativeJointInput(joint))
        if base.kp or base.kd:
            raise ValueError(f"{spec.name}: cannot combine a direct motor with an active servo on {joint}")
        supplied[joint] = replace(base, kp=0., kd=0.)
        rows.append(NativeTargetActuator(
            spec.name, "joint", f"{asset.name}::{joint}", None, (1., 0., 0., 0., 0., 0.),
            spec.control_range, spec.force_range, 1., 0., 0., authored_motor=True,
        ))
    return tuple(rows)


def _limited_range(item, key, name, autolimits, *, required=False):
    setting = item.get(key + "limited", "auto")
    if setting not in {"auto", "true", "false"}:
        raise ValueError(f"{name}: invalid {key}limited value")
    if required:
        setting = "true"
    attr = key + "range"
    bounds = tuple(_numbers(item, attr, 2, name)) if attr in item.attrib else None
    if bounds is not None:
        if bounds[0] >= bounds[1] or max(map(abs, bounds)) > np.finfo(np.float32).max:
            raise ValueError(f"{name}: invalid {attr}")
        if setting == "auto" and not autolimits:
            raise ValueError(f"{name}: {attr} requires explicit {key}limited with autolimits disabled")
    if setting == "true" and bounds is None:
        raise ValueError(f"{name}: {key}limited requires {attr}")
    return bounds if setting != "false" else None


_GENERAL_ATTRIBUTES = {
    "dyntype", "gaintype", "biastype", "dynprm", "gainprm", "biasprm",
    "actdim", "actlimited", "actrange", "actearly",
}


def _general_actuation(item, name, autolimits):
    dynamics = item.get("dyntype", "none")
    gain = item.get("gaintype", "fixed")
    bias = item.get("biastype", "none")
    if dynamics not in {"none", "integrator", "filter", "filterexact"}:
        raise ValueError(f"{name}: unsupported dyntype {dynamics!r}")
    if gain not in {"fixed", "affine"} or bias not in {"none", "affine"}:
        raise ValueError(f"{name}: unsupported general gain or bias type")
    early = item.get("actearly", "false")
    if early not in {"true", "false"}:
        raise ValueError(f"{name}: invalid actearly value")
    state_count = int(dynamics != "none")
    if "actdim" in item.attrib and item.attrib["actdim"] != str(state_count):
        raise ValueError(f"{name}: {dynamics} requires actdim={state_count}")
    activation_range = _limited_range(item, "act", name, autolimits)
    if not state_count and (activation_range is not None or early == "true"):
        raise ValueError(f"{name}: activation limits and actearly require dynamics")

    def parameters(key, default):
        width = len(item.get(key, "0").split())
        if not 1 <= width <= 10:
            raise ValueError(f"{name}: {key} requires one to ten values")
        values = tuple(_numbers(item, key, width, name, (default,)))
        if max(map(abs, values)) > np.finfo(np.float32).max:
            raise ValueError(f"{name}: {key} exceeds the float32 range")
        return values + (0.,) * (10 - len(values))

    dynprm = parameters("dynprm", 1.)
    if dynamics in {"filter", "filterexact"} and np.float32(dynprm[0]) <= 0.:
        raise ValueError(f"{name}: filter requires a positive time constant")
    return NativeGeneralActuation(
        dynamics, gain, bias, dynprm, parameters("gainprm", 1.), parameters("biasprm", 0.),
        activation_range, early == "true",
    )


_SHORTCUT_ATTRIBUTES = {
    "intvelocity": {"kp", "kv", "actlimited", "actrange"},
    "damper": {"kv"},
    "cylinder": {"timeconst", "area", "diameter", "bias"},
}


def _shortcut_actuation(item, name, autolimits, *, kp, kv):
    def parameters(values):
        if not all(np.isfinite(value) and abs(value) <= np.finfo(np.float32).max
                   for value in values):
            raise ValueError(f"{name}: actuator parameters must fit finite float32 values")
        return values + (0.,) * (10 - len(values))

    def scalar(attribute, default):
        return float(_numbers(item, attribute, 1, name, (default,))[0])

    if item.tag == "intvelocity":
        return NativeGeneralActuation(
            "integrator", "fixed", "affine", parameters((1.,)), parameters((kp,)),
            parameters((0., -kp, -kv)), _limited_range(item, "act", name, autolimits, required=True),
            False,
        )
    if item.tag == "damper":
        return NativeGeneralActuation(
            "none", "affine", "none", parameters((1.,)), parameters((0., 0., -kv)),
            parameters(()), None, False,
        )

    time_constant = scalar("timeconst", 1.)
    if not 0. < time_constant <= np.finfo(np.float32).max or np.float32(time_constant) == 0.:
        raise ValueError(f"{name}: cylinder requires a positive float32 time constant")
    diameter = scalar("diameter", -1.)
    area = scalar("area", 1.)
    if diameter >= 0.:
        area = np.pi / 4. * diameter * diameter
    bias = tuple(_numbers(item, "bias", 3, name, (0., 0., 0.)))
    return NativeGeneralActuation(
        "filter", "fixed", "affine", parameters((time_constant,)), parameters((area,)),
        parameters(bias), None, False,
    )


def _muscle_length_policy(root):
    compiler = root.find("compiler")
    options = None if compiler is None else _child(compiler, "lengthrange", "MJCF compiler", required=False)
    if options is None:
        return "muscle", True, False
    _attributes(options, {"mode", "useexisting", "uselimit"}, "MJCF compiler lengthrange")
    _children(options, set(), "MJCF compiler lengthrange")
    mode = options.get("mode", "muscle")
    use_existing, use_limit = options.get("useexisting", "true"), options.get("uselimit", "false")
    if mode not in {"none", "muscle"}:
        raise NotImplementedError(f"MJCF compiler lengthrange mode {mode!r} is unsupported")
    if any(value not in {"true", "false"} for value in (use_existing, use_limit)):
        raise ValueError("MJCF compiler lengthrange flags must be true or false")
    return mode, use_existing == "true", use_limit == "true"


def _estimate_muscle_length(name, mode, target, gear, joint_bounds, tendons, *, use_limit, has_equalities):
    tendon = tendons.get(target) if mode == "tendon" else None
    direct_bounds = joint_bounds.get(target) if tendon is None else tendon.limits
    if use_limit and direct_bounds is not None:
        # MJCF's uselimit option copies the target limits directly.
        return direct_bounds
    if mode in JOINT_TRANSMISSIONS:
        coefficients = {target: 1.}
    elif tendon is not None and tendon.kind == "fixed":
        coefficients = {}
        for _, joint, coefficient in tendon.path:
            coefficients[joint] = coefficients.get(joint, 0.) + coefficient
        coefficients = {joint: coefficient for joint, coefficient in coefficients.items() if coefficient}
    else:
        raise ValueError(f"{name}: automatic muscle lengthrange requires an affine transmission or uselimit")

    if has_equalities or any(
        row is not tendon and row.limits is not None
        and (row.kind == "spatial" or any(joint in coefficients for _, joint, _ in row.path))
        for row in tendons.values()
    ):
        raise ValueError(f"{name}: coupled constraints require an explicit muscle lengthrange")
    if not coefficients or gear == 0.:
        raise ValueError(f"{name}: muscle transmission has no varying length")
    lower = upper = 0.
    for joint, coefficient in coefficients.items():
        bounds = joint_bounds.get(joint)
        if bounds is None:
            lower, upper = -np.inf, np.inf
            break
        a, b = sorted(coefficient * value for value in bounds)
        lower += a
        upper += b
    if tendon is not None and tendon.limits is not None:
        lower = max(lower, tendon.limits[0])
        upper = min(upper, tendon.limits[1])
    if not np.isfinite((lower, upper)).all() or lower >= upper:
        raise ValueError(f"{name}: cannot determine a finite increasing muscle lengthrange")
    return tuple(sorted((gear * lower, gear * upper)))


def _muscle_actuation(item, name, length_range):
    def values(attribute, defaults):
        return tuple(_numbers(item, attribute, len(defaults), name, defaults))

    normalized_range = values("range", (.75, 1.05))
    time_constants = values("timeconst", (.01, .04))
    smoothing, = values("tausmooth", (0.,))
    force, = values("force", (-1.,))
    scale, = values("scale", (200.,))
    lmin, = values("lmin", (.5,))
    lmax, = values("lmax", (1.6,))
    vmax, = values("vmax", (1.5,))
    fpmax, = values("fpmax", (1.3,))
    fvmax, = values("fvmax", (1.2,))
    gains = (*normalized_range, force, scale, lmin, lmax, vmax, fpmax, fvmax, 0.)
    numbers = (*length_range, *time_constants, smoothing, *gains)
    if max(map(abs, numbers)) > np.finfo(np.float32).max:
        raise ValueError(f"{name}: muscle parameters must fit finite float32 values")
    if not np.float32(length_range[0]) < np.float32(length_range[1]):
        raise ValueError(f"{name}: muscle lengthrange must be increasing in float32")
    if not 0. <= np.float32(normalized_range[0]) < np.float32(normalized_range[1]):
        raise ValueError(f"{name}: muscle range must be nonnegative and increasing in float32")
    if (min(map(np.float32, time_constants)) <= 0. or smoothing < 0.
            or not 0. <= lmin < 1. < lmax or np.float32(vmax) <= 0.
            or (force < 0. and np.float32(scale) <= 0.) or min(fpmax, fvmax) < 0.):
        raise ValueError(f"{name}: invalid muscle timescale or force-curve parameters")
    return NativeGeneralActuation(
        "muscle", "muscle", "muscle", (*time_constants, smoothing, *((0.,) * 7)),
        gains, gains, None, False, length_range,
    )


_DC_MOTOR_PARAMETERS = {
    "resistance": 1, "motorconst": 2, "nominal": 3, "saturation": 3,
    "inductance": 2, "controller": 6, "thermal": 6, "cogging": 3, "lugre": 5,
}


def _dc_motor_actuation(item, name, force_range):
    def values(key):
        capacity = _DC_MOTOR_PARAMETERS[key]
        if key not in item.attrib:
            return (0.,) * capacity
        width = len(item.attrib[key].split())
        if not 1 <= width <= capacity:
            raise ValueError(f"{name}: {key} requires one to {capacity} finite values")
        return (*map(float, _numbers(item, key, width, name)), *((0.,) * (capacity - width)))

    mode = item.get("input", "voltage")
    modes = {"voltage": 0, "position": 1, "velocity": 2}
    if mode not in modes:
        raise ValueError(f"{name}: invalid DC motor input {mode!r}")

    resistance, = values("resistance")
    torque_constant, emf_constant = values("motorconst")
    rated_voltage, stall_torque, no_load_speed = values("nominal")
    if rated_voltage > 0. and emf_constant <= 0. and no_load_speed > 0.:
        emf_constant = rated_voltage / no_load_speed
    if torque_constant > 0. and emf_constant > 0.:
        constant = np.sqrt(torque_constant) * np.sqrt(emf_constant)
    else:
        constant = max(torque_constant, emf_constant)
    if resistance == 0. and rated_voltage > 0. and stall_torque > 0.:
        resistance = constant * rated_voltage / stall_torque

    torque_limit, current_limit, current_rate = values("saturation")
    if min(torque_limit, current_limit, current_rate) < 0.:
        raise ValueError(f"{name}: DC motor saturation values must be nonnegative")
    torque_limit = torque_limit or constant * current_limit
    if torque_limit > 0.:
        force_range = (-torque_limit, torque_limit)

    inductance, time_constant = values("inductance")
    if min(inductance, time_constant) < 0.:
        raise ValueError(f"{name}: DC motor inductance and time constant must be nonnegative")
    if inductance > 0. and resistance > 0.:
        time_constant = inductance / resistance
    kp, ki, kd, slew, integral_limit, voltage_limit = values("controller")
    thermal_resistance, capacitance, thermal_time, temperature_coefficient, reference, ambient = values("thermal")
    if min(thermal_resistance, capacitance, thermal_time) < 0.:
        raise ValueError(f"{name}: DC motor thermal parameters must be nonnegative")
    if thermal_resistance or capacitance or thermal_time:
        if thermal_time > 0.:
            if thermal_resistance > 0. and capacitance == 0.:
                capacitance = thermal_time / thermal_resistance
            elif capacitance > 0. and thermal_resistance == 0.:
                thermal_resistance = thermal_time / capacitance
        if min(thermal_resistance, capacitance) <= 0.:
            raise ValueError(f"{name}: DC motor thermal resistance and capacitance must be positive")
    else:
        temperature_coefficient = reference = ambient = 0.

    stiffness, damping, coulomb, static, stribeck = values("lugre")
    if stiffness <= 0.:
        stiffness = damping = coulomb = static = stribeck = 0.
    dyn = (time_constant, current_rate, thermal_resistance, capacitance, ambient, stiffness,
           damping, slew, integral_limit, 0.)
    gain = (resistance, constant, temperature_coefficient, reference, kp, ki, kd,
            voltage_limit, modes[mode], 0.)
    bias = (*values("cogging"), coulomb, static, stribeck, 0., 0., 0., 0.)
    numeric = (*dyn, *gain, *bias, *(force_range or ()))
    if not all(np.isfinite(value) and abs(value) <= np.finfo(np.float32).max for value in numeric):
        raise ValueError(f"{name}: DC motor parameters must fit finite float32 values")
    if min(np.float32(resistance), np.float32(constant)) <= 0.:
        raise ValueError(f"{name}: DC motor resistance and effective motor constant must be positive")
    if thermal_resistance > 0. and min(np.float32(thermal_resistance), np.float32(capacitance)) <= 0.:
        raise ValueError(f"{name}: DC motor thermal parameters underflow float32")
    # Slots use the same order as the native integrator and survive partial reset as a block.
    slots = tuple(label for label, enabled in (
        ("slew", slew), ("integral", ki), ("temperature", thermal_resistance),
        ("bristle", stiffness), ("current", time_constant),
    ) if np.float32(enabled) > 0.)
    return force_range, NativeGeneralActuation(
        "dcmotor", "dcmotor", "dcmotor", dyn, gain, bias, None, True, activation_fields=slots,
    )


def require_actuator_input_contracts(frontend, actuators):
    if getattr(frontend, "MUSCLE_ACTUATOR_INPUT_CONTRACT", None) != 1 and any(
        row.general is not None and row.general.dynamics == "muscle" for row in actuators
    ):
        raise ValueError("PhyCore muscle actuator input contract v1 is required")
    if getattr(frontend, "DC_MOTOR_INPUT_CONTRACT", None) != 1 and any(
        row.general is not None and row.general.dynamics == "dcmotor" for row in actuators
    ):
        raise ValueError("PhyCore DC motor input contract v1 is required")




def general_parameters(row):
    value = row.general
    if value is None:
        return None
    parameters = (value.dynamics, value.gain_type, value.bias_type, value.dynamics_parameters,
                  value.gain_parameters, value.bias_parameters, value.activation_range, value.activation_early)
    if value.length_range is not None or value.activation_fields is not None:
        parameters += (value.length_range,)
    if value.activation_fields is not None:
        parameters += (value.activation_count,)
    return parameters


def bind_target_actuators(rows, joint_ids, body_ids, site_ids):
    targets = {"site": site_ids, "body": body_ids,
               **{mode: joint_ids for mode in JOINT_TRANSMISSIONS}}
    return tuple(
        (row.transmission, targets[row.transmission][row.target],
         site_ids.get(row.reference_site, -1), row.gear, row.control_range, row.force_range,
         row.gain, row.position_feedback, row.velocity_feedback, general_parameters(row))
        for row in rows
    )


def bind_tendon_actuators(frontend, actuators, tendons):
    ids = {row.name: i for i, row in enumerate(tendons)}
    rows = []
    for row in actuators:
        values = (ids[row.tendon], row.gear, row.control_range, row.force_range,
                  row.gain, row.position_feedback, row.velocity_feedback)
        if row.general is not None:
            if getattr(frontend, "TENDON_GENERAL_ACTUATOR_INPUT_CONTRACT", None) != 1:
                raise ValueError("PhyCore general tendon actuator input contract v1 is required")
            values += (general_parameters(row),)
        rows.append(values)
    return tuple(rows)


def read_mjcf_actuators(root, instance, tendons, sites, bodies, joints, *, autolimits, joint_bounds):
    range_mode, use_existing, use_limit = _muscle_length_policy(root)
    joint_bounds = {f"{instance}::{name}": bounds for name, bounds in joint_bounds.items()}
    tendon_by_name = {row.name: row for row in tendons}
    equalities = root.find("equality")
    group = _child(root, "actuator", "MJCF", required=False)
    if group is None:
        return (), ()
    _attributes(group, set(), "MJCF actuator")
    gains = {"motor": set(), "position": {"kp", "kv"}, "velocity": {"kv"},
             "general": _GENERAL_ATTRIBUTES, "adhesion": {"gain"},
             "muscle": {"lengthrange", "range", "timeconst", "tausmooth", "force", "scale",
                        "lmin", "lmax", "vmax", "fpmax", "fvmax"},
             "dcmotor": set(_DC_MOTOR_PARAMETERS) | {"input"}, **_SHORTCUT_ATTRIBUTES}
    _children(group, set(gains), "autonomous MJCF actuator")
    names, tendon_rows, spatial_rows = set(), [], []
    joint_targets = {f"{instance}::{joint}" for joint in joints}
    targets = {"tendon": {row.name for row in tendons},
               "site": {f"{instance}::{site}" for site in sites},
               "body": {f"{instance}::{body}" for body in bodies},
               **{mode: joint_targets for mode in JOINT_TRANSMISSIONS}}
    for item in group:
        name = f"{instance}::{_name(item, 'name', 'MJCF actuator')}"
        if name in names:
            raise ValueError(f"{name}: duplicate MJCF actuator")
        names.add(name)
        _attributes(item, {"name", "refsite", "gear", "ctrllimited", "ctrlrange",
                           "forcelimited", "forcerange"} | targets.keys() | gains[item.tag], name)
        _children(item, set(), name)
        modes = targets.keys() & item.attrib.keys()
        if len(modes) != 1:
            raise ValueError(f"{name}: exactly one tendon, site, body, joint or jointinparent target is required")
        mode, = modes
        target = f"{instance}::{_name(item, mode, name)}"
        if target not in targets[mode]:
            raise ValueError(f"{name}: unknown {mode} {target!r}")
        reference = None
        if "refsite" in item.attrib:
            reference = f"{instance}::{_name(item, 'refsite', name)}"
            if mode != "site" or reference not in targets["site"]:
                raise ValueError(f"{name}: invalid reference site {reference!r}")
        if item.tag == "adhesion" and mode != "body":
            raise ValueError(f"{name}: adhesion requires a body target")
        if mode == "body" and item.tag not in {"adhesion", "general"}:
            raise ValueError(f"{name}: body transmission requires adhesion or general")
        width = len(item.get("gear", "1").split())
        if not 1 <= width <= 6:
            raise ValueError(f"{name}: gear requires one to six values")
        gears = tuple(_numbers(item, "gear", width, name, (1.,)))
        if max(map(abs, gears)) > np.finfo(np.float32).max:
            raise ValueError(f"{name}: gear exceeds the float32 range")
        control_range = _limited_range(item, "ctrl", name, autolimits, required=item.tag == "damper")
        force_range = _limited_range(item, "force", name, autolimits)
        if item.tag in {"adhesion", "damper"} and (control_range is None or control_range[0] < 0.):
            raise ValueError(f"{name}: {item.tag} requires a nonnegative control range")
        kp = float(_numbers(item, "kp", 1, name, (1. if item.tag in {"position", "intvelocity"} else 0.,))[0])
        kv = float(_numbers(item, "kv", 1, name, (1. if item.tag == "velocity" else 0.,))[0])
        if min(kp, kv) < 0. or max(kp, kv) > np.finfo(np.float32).max:
            raise ValueError(f"{name}: kp and kv must be nonnegative float32 values")
        general = None
        if item.tag == "general":
            general = _general_actuation(item, name, autolimits)
        elif item.tag == "muscle":
            if "lengthrange" in item.attrib and (use_existing or range_mode == "none"):
                length_range = tuple(_numbers(item, "lengthrange", 2, name))
            elif range_mode == "none":
                raise ValueError(f"{name}: muscle requires lengthrange when automatic estimation is disabled")
            else:
                length_range = _estimate_muscle_length(
                    name, mode, target, float(gears[0]), joint_bounds, tendon_by_name,
                    use_limit=use_limit, has_equalities=equalities is not None and len(equalities) > 0,
                )
            general = _muscle_actuation(item, name, length_range)
        elif item.tag == "dcmotor":
            force_range, general = _dc_motor_actuation(item, name, force_range)
        elif item.tag in _SHORTCUT_ATTRIBUTES:
            general = _shortcut_actuation(item, name, autolimits, kp=kp, kv=kv)
        gain = {"motor": 1., "position": kp, "velocity": kv}.get(item.tag, 0.)
        if item.tag == "adhesion":
            gain = float(_numbers(item, "gain", 1, name, (1.,))[0])
            if not 0. <= gain <= np.finfo(np.float32).max:
                raise ValueError(f"{name}: adhesion gain must be a nonnegative float32 value")
        row = (control_range, force_range, gain, kp, kv, general)
        if mode == "tendon":
            tendon_rows.append(NativeTendonActuator(name, target, float(gears[0]), *row))
        else:
            spatial_rows.append(NativeTargetActuator(
                name, mode, target, reference, gears + (0.,) * (6 - width), *row,
            ))
    return tuple(tendon_rows), tuple(spatial_rows)
