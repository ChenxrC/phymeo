"""Use the array types expected by the installed Newton model builder."""

from importlib.util import find_spec

if find_spec("newton.backend") is None:
    import warp as wp
else:
    from newton.backend import wp

__all__ = ["wp"]
