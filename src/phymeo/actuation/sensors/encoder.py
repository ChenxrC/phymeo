from dataclasses import dataclass

from .base import Measurement, Sensor


@dataclass(frozen=True, slots=True)
class Encoder(Sensor):
    """Ideal position and velocity readback in the transmission coordinate."""

    def sample(self, position, velocity, memory, dt):
        return Measurement(position, velocity)
