"""XPBD batch contract retained for existing SDK packaging and consumers."""

from ._particle_batch import ParticleBatch as _ParticleBatch


class ParticleBatch(_ParticleBatch):
    solver_name = "xpbd"
