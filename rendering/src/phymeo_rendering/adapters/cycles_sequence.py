"""Filter the HDR reflection pass of one uninterrupted Cycles shot.

Run python -m phymeo_rendering.adapters.cycles_sequence captures filtered.
Input pairs use capture-0001.exr and pose-0001.json as in the rendering README.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np

from .cycles_passes import read_specular_exr, rigid_screen_motion
from ..specular_temporal import SpecularNeighbor, denoise_specular


def filter_shot(directory, destination, *, frame=None, strength=1.0):
    """Write scene-linear RGB EXRs, borrowing only immediately adjacent original frames.

    Each input directory represents one continuous shot with stable object IDs.
    A gap in frame numbers starts a fresh history. Re-running replaces each
    output atomically after encoding succeeds. Return the number of outputs.
    """
    import OpenEXR

    directory = Path(directory)
    paths = {}
    for path in directory.glob("capture-*.exr"):
        match = re.fullmatch(r"capture-(-?\d+)\.exr", path.name)
        if not match:
            continue
        token = match.group(1)
        index = int(token)
        if index in paths:
            raise ValueError(f"Multiple EXRs for frame {index} in {directory}")
        paths[index] = (path, directory / f"pose-{token}.json", token)
    if not paths:
        raise ValueError(f"No capture-*.exr frames found in {directory}")
    if frame is not None and frame not in paths:
        raise ValueError(f"No capture for frame {frame}")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be between zero and one")

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)

    @lru_cache(maxsize=3)
    def load(index):
        image_path, pose_path, _ = paths[index]
        pose = json.loads(pose_path.read_text(encoding="utf-8"))
        image, position = read_specular_exr(image_path, shot=str(directory))
        return image, position, pose

    indices = sorted(paths) if frame is None else [frame]
    for index in indices:
        current, position, pose = load(index)
        neighbors = []
        for adjacent in (index - 1, index + 1):
            if adjacent not in paths:
                continue
            other, other_position, other_pose = load(adjacent)
            motion, depth = rigid_screen_motion(position, current.material_id, pose, other_pose, return_depth=True)
            reverse = rigid_screen_motion(other_position, other.material_id, other_pose, pose)
            neighbors.append(SpecularNeighbor(other, motion, reverse_motion=reverse, projected_depth=depth))
        rgb = denoise_specular(current, neighbors, strength=strength).beauty
        channels = {key: np.ascontiguousarray(rgb[..., channel]) for channel, key in enumerate("RGB")}
        output = destination / f"filtered-{paths[index][2]}.exr"
        with NamedTemporaryFile(dir=destination, suffix=".exr", delete=False) as handle:
            temp = Path(handle.name)
        try:
            OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION}, channels).write(str(temp))
            temp.replace(output)
        finally:
            temp.unlink(missing_ok=True)
    return len(indices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--frame", type=int, help="write one frame, using available neighbors")
    parser.add_argument("--strength", type=float, default=1.0, help="temporal filter strength from 0 to 1")
    args = parser.parse_args()
    count = filter_shot(args.captures, args.destination, frame=args.frame, strength=args.strength)
    print(f"Wrote {count} filtered HDR frame(s) to {args.destination}")


if __name__ == "__main__":
    main()
