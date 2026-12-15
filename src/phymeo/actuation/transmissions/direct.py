from .fixed_gear import FixedGear, FixedTransmission


def Direct(joint=None) -> FixedTransmission:
    """A unit transmission, optionally bound to an existing joint source."""
    return FixedGear(joint, ratio=1.0)
