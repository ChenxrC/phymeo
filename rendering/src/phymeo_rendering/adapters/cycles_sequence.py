"""Filter the HDR reflection pass of one uninterrupted Cycles shot.

Run python -m phymeo_rendering.adapters.cycles_sequence captures filtered.
Input pairs use capture-0001.exr and pose-0001.json as in the rendering README.
"""
import argparse
from contextlib import ExitStack
from functools import lru_cache
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np

from .cycles_passes import read_specular_exr, rigid_screen_motion
from ..specular_temporal import SpecularNeighbor, denoise_raw_specular, denoise_specular
from ..denoising import OIDNDenoiser
from .cycles_raw import read_raw_specular_exr


def filter_shot(directory, destination, *, frame=None, strength=1.0, mode="post-first",
                history_radius=None, denoiser=None):
    """Write scene-linear RGB EXRs using original frames within one shot.

    Each input directory represents one continuous shot with stable object IDs.
    A gap in frame numbers starts a fresh history. Re-running replaces each
    output atomically after encoding succeeds. Raw-first accumulates raw direct
    light before guided spatial OIDN; it requires raw_direct=True captures and
    a caller's open OIDNDenoiser or PHYMEO_OIDN_LIBRARY. Default history extends
    one frame in each direction for post-first, two for raw-first.
    """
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
    for path in (directory / "layers").glob("*.exr"):
        token = path.stem
        if not re.fullmatch(r"-?\d+", token):
            continue
        if int(token) in paths:
            raise ValueError(f"Multiple EXRs for frame {int(token)} in {directory}")
        paths[int(token)] = (path, directory / "poses" / f"{token}.json", token)
    if not paths:
        raise ValueError(f"No capture-*.exr frames found in {directory}")
    if frame is not None and frame not in paths:
        raise ValueError(f"No capture for frame {frame}")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be between zero and one")
    if mode not in ("raw-first", "post-first"):
        raise ValueError("mode must be raw-first or post-first")
    radius = (2 if mode == "raw-first" else 1) if history_radius is None else history_radius
    if type(radius) is not int or not 0 <= radius <= 4:
        raise ValueError("history_radius must be an integer from 0 to 4")

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)

    with ExitStack() as stack:
        if mode == "raw-first" and denoiser is None:
            denoiser = stack.enter_context(OIDNDenoiser())
        return _filter_frames(paths, str(directory), destination, frame, strength, mode, radius, denoiser)


def _filter_frames(paths, shot, destination, frame, strength, mode, radius, denoiser):
    import OpenEXR

    reader = read_raw_specular_exr if mode == "raw-first" else read_specular_exr

    @lru_cache(maxsize=2*radius+1)
    def load(index):
        image_path, pose_path, _ = paths[index]
        pose = json.loads(pose_path.read_text(encoding="utf-8"))
        image, position = reader(image_path, shot=pose.get("shot", shot))
        return image, position, pose

    indices = sorted(paths) if frame is None else [frame]
    for index in indices:
        current, position, pose = load(index)
        neighbors = []
        guide = current.direct if mode == "raw-first" else current
        for step in (-1, 1):
            for distance in range(1, radius+1):
                adjacent = index + step*distance
                if strength == 0 or adjacent not in paths:
                    break
                other, other_position, other_pose = load(adjacent)
                other_guide = other.direct if mode == "raw-first" else other
                if guide.shot != other_guide.shot:
                    break
                motion, depth = rigid_screen_motion(position, guide.material_id, pose, other_pose, return_depth=True)
                reverse = rigid_screen_motion(other_position, other_guide.material_id, other_pose, pose)
                neighbors.append(SpecularNeighbor(other_guide, motion, reverse_motion=reverse, projected_depth=depth))
        if mode == "raw-first":
            rgb = denoise_raw_specular(current, neighbors, strength=strength, denoiser=denoiser).beauty
        else:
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
    parser.add_argument("--mode", choices=("post-first", "raw-first"), default="post-first")
    parser.add_argument("--history-radius", type=int, help="maximum contiguous frames in each direction (0-4)")
    args = parser.parse_args()
    count = filter_shot(args.captures, args.destination, frame=args.frame, strength=args.strength,
                        mode=args.mode, history_radius=args.history_radius)
    print(f"Wrote {count} filtered HDR frame(s) to {args.destination}")


if __name__ == "__main__":
    main()
