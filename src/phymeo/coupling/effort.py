"""How one mechanical solve receives the efforts of independent drive clocks."""

from dataclasses import fields
from enum import StrEnum

import numpy as np


class EffortTransfer(StrEnum):
    """Select the mechanical input without changing the actuator's end state."""

    START = "start"
    END = "end"
    MEAN = "mean"
    PREDICTED_MEAN = "predicted_mean"


def _efforts(sample):
    if sample.ports:
        return tuple(p.effort for p in sample.ports.values())
    return (sample.effort,)


def _commands(control, members):
    """Flatten held controller targets or named inputs in registration order."""
    from ..actuation.command import PortCommand

    packet = control.freeze()
    plan = control._model.actuation
    values = []
    for member in members:
        command = packet.actuator_commands[plan.index(member)]
        if isinstance(command, PortCommand):
            for _, value in command.entries:
                values.extend(value if isinstance(value, tuple) else (value,))
        else:
            values.extend(getattr(command, f.name) for f in fields(command))
    return tuple(values)


class _EffortInterval:
    """Latch one forecast before any substep and collect means without storing a trace."""

    def __init__(self, transfer, predictor, schedule, state, control, dt):
        self.transfer = transfer
        self.slices = {}
        self.ports = []
        initial = []
        held = []
        for group, _, count, _ in schedule:
            for member in group.members:
                sample = state.actuator(member)
                start = len(initial)
                initial.extend(_efforts(sample))
                self.slices[member] = slice(start, len(initial))
                self.ports.extend(
                    (member.world, member.name, port) for port in (sample.ports or (None,))
                )
                if not count:
                    held.append(self.slices[member])
        self.selected = np.array(initial, dtype=float)
        self.mean = self.selected.copy()
        if transfer is EffortTransfer.PREDICTED_MEAN:
            self.commands = _commands(control, self.slices)
            if len(held) < len(self.slices):
                prediction = predictor.predict_effort(
                    state, tuple(initial), commands=self.commands, dt=dt
                )
                forecast = np.array(prediction, dtype=float, copy=True)
                if forecast.shape != self.selected.shape or not np.isfinite(forecast).all():
                    raise ValueError("predict_effort must return one finite value per port")
                for row in held:
                    forecast[row] = self.selected[row]
                self.selected = forecast

    def collect(self, trial, member, sample, *, weight, first, last):
        row = self.slices[member]
        if self.transfer is not EffortTransfer.START:
            if first:
                # A fixed-point retry replaces the preceding trial's measurements.
                self.mean[row] = 0.0
            self.mean[row] += weight * np.asarray(_efforts(sample))
        if self.transfer is EffortTransfer.MEAN:
            trial.weight_load(member, weight, last=last)
        elif last and trial._frozen_loads is None:
            trial.select_effort(member, self.selected[row])

    def diagnostics(self):
        result = {"effort_ports": tuple(self.ports)}
        if self.transfer is not EffortTransfer.START:
            result["mean_effort"] = tuple(self.mean.tolist())
        if self.transfer is not EffortTransfer.MEAN:
            result["selected_effort"] = tuple(self.selected.tolist())
        return result
