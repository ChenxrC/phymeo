"""Explicit, application-owned catalog of reusable actuator port contracts."""

from .descriptor import ModelDescriptor
from .external import ExternalModel


class ModelRegistry:
    def __init__(self):
        self._descriptors = {}

    def register(self, descriptor: ModelDescriptor):
        if not isinstance(descriptor, ModelDescriptor):
            raise TypeError("expected ModelDescriptor")
        key = (descriptor.type_id, descriptor.version)
        if key in self._descriptors and self._descriptors[key] != descriptor:
            raise ValueError(f"conflicting model descriptor for {key}")
        self._descriptors[key] = descriptor

    def lookup(self, type_id, version="1"):
        return self._descriptors[type_id, version]

    def create(self, type_id, *, backend, version="1", name=None, fixed_dt=None):
        return ExternalModel(
            descriptor=self.lookup(type_id, version), backend=backend, name=name, fixed_dt=fixed_dt
        )
