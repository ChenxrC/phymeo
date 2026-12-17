"""Use the original RobotR3 Model Exchange integrator, only for --drive fmu."""

import importlib.util
import json
from contextlib import contextmanager

import numpy as np

from phymeo import actuation as ac


@contextmanager
def open_drive(root, initial):
    # The caller supplies a trusted legacy checkout, including its Python ME integrator.
    script = root / "integrations/phycore/robotr3/drive.py"
    spec = importlib.util.spec_from_file_location("robotr3_me", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    report = root / "test_data/20261123ForWangH/RobotR3SixAxisSplit/verification/results.json"
    preload = [r["original_Nm"] for r in json.loads(report.read_bytes())["initial_torques"]]
    model = mod.RobotR3Drive(initial, preload)
    # A memory value denotes an accepted input prefix. A retry can branch from it.
    history = [None]
    cursor = 0

    class ModelExchange(ac.ExternalBackend):
        capabilities = ac.Capabilities(substepping=True)

        def initial_memory(self):
            return (0.0,)

        def evaluate(self, inputs, memory, dt):
            nonlocal model, cursor
            if dt != model.dt:
                raise ValueError("drive and Model Exchange integration periods must agree")
            parent = int(memory[0])
            if parent != cursor:
                replay = []
                pos = parent
                while pos:
                    pos, angle, speed = history[pos]
                    replay.append((angle, speed))
                model.close()
                model = mod.RobotR3Drive(initial, preload)
                for angle, speed in reversed(replay):
                    if not model.step(angle, speed):
                        raise RuntimeError("FMU stopped while restoring its input history")

            angle = np.array([inputs[f"axis{i}MotorAngle"] for i in range(1, 7)])
            speed = np.array([inputs[f"axis{i}MotorSpeed"] for i in range(1, 7)])
            cursor = -1
            if not model.step(angle, speed):
                raise RuntimeError("FMU stopped inside the requested communication interval")
            history.append((parent, angle, speed))
            cursor = len(history) - 1
            torque = {f"axis{i}Torque": value for i, value in enumerate(model.torque, 1)}
            return ac.ExternalResult(torque, (float(cursor),))

    try:
        yield ModelExchange(), model.torque.copy()
    finally:
        model.close()
