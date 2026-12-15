"""Read optional independent raw-direct Cycles AOVs for pre-OIDN accumulation."""
import numpy as np

from ..specular_temporal import RawDirectFrame, RawSpecularFrame


def read_raw_specular_exr(path, *, shot=None):
    """Load a raw_direct=True EXR and return (RawSpecularFrame, world positions)."""
    import OpenEXR

    with OpenEXR.File(str(path), separate_channels=True) as file:
        channels = file.channels()

        def plane(name):
            if name not in channels:
                raise ValueError(f"Raw-first needs EXR channel {name}; capture with raw_direct=True")
            return channels[name].pixels

        def vector(name, axes="RGB"):
            return np.stack([plane(name + "." + axis) for axis in axes], axis=-1)

        ids = plane("Object.V")
        if not np.isfinite(ids).all() or (ids != np.rint(ids)).any():
            raise ValueError("object index pass must contain finite integral IDs")
        ids = ids.astype(np.int32)
        depth = np.where(ids > 0, plane("Depth.V"), np.inf)
        raw = vector("RawDirect")
        direct = RawDirectFrame(raw, raw, depth, vector("Normal","XYZ"), plane("Roughness.V"), ids, shot)
        frame = RawSpecularFrame(direct, vector("RawIndirect"), vector("Residual"),
                                 vector("DenoisingAlbedo"), vector("DenoisingNormal","XYZ"))
        return frame, vector("Position","XYZ")
