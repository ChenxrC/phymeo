"""Quantities on actuator connections, independent of the executing backend."""

from enum import StrEnum


class Signal(StrEnum):
    POSITION = "position"
    VELOCITY = "velocity"
    EFFORT = "effort"
    DUTY = "duty"
    VOLTAGE = "voltage"
    CURRENT = "current"
    PRESSURE = "pressure"
    FLOW_RATE = "flow_rate"
    VALVE_OPENING = "valve_opening"
    TEMPERATURE = "temperature"
    CUSTOM = "custom"


class EffortMode(StrEnum):
    EXPLICIT = "explicit"
    IMPLICIT = "implicit"


def controller_output(output, output_space):
    """Legacy output_space names only the Newton effort and duty spaces."""
    if output_space is not None:
        if output_space not in ("effort", "duty"):
            raise ValueError("output_space requires effort or duty")
        if output is not None and Signal(output) != output_space:
            raise ValueError("output and output_space disagree")
        output = output_space
    if output is None:
        return None
    signal = Signal(output)
    if signal is Signal.CUSTOM:
        raise ValueError("custom controller outputs require a typed command")
    return signal
