"""Small, device-free orbit camera for the coupled-box browser and desktop views.

Camera axes are +X right, +Y up, -Z forward. Orbit angles are radians around
current camera-local axes (yaw, then pitch); no world-up reconstruction occurs
at a pole. Pan distances are metres; positive logarithmic zoom moves away.
Only the UI owner mutates this object. Send its immutable ``pose`` to workers.
"""
from math import cos, exp, hypot, isfinite, log, sin
from numbers import Real

import numpy as np

from phymeo_rendering.cameras import Camera
from phymeo_rendering.scene import Pose


_PRESETS = {
    "overview": ((.27, -.67, .57), (0., 0., .25), (0., 0., 1.)),
    "overhead": ((0., 0., 1.), (0., 0., .25), (0., 1., 0.)),
}


def _real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite") from error
    if not isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _vector(value, name):
    values = tuple(value)
    if len(values) != 3:
        raise ValueError(f"{name} must have three components")
    return np.array([_real(x, name) for x in values], dtype=float)


def _unit(value, name):
    norm = hypot(*value)
    if not isfinite(norm) or norm == 0:
        raise ValueError(f"{name} must have a finite nonzero length")
    return value / norm


def _multiply(a, b):
    return np.r_[a[3] * b[:3] + b[3] * a[:3] + np.cross(a[:3], b[:3]),
                 a[3] * b[3] - a[:3] @ b[:3]]


def _matrix(q):
    x, y, z, w = q
    return np.array(((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)),
                     (2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)),
                     (2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y))))


def _orientation(right, up, back):
    # Same symmetric XYZW extraction as the existing _panda_scene.look_at;
    # this also preserves the exact overhead/half-turn conventions.
    a, b, c = np.column_stack((right, up, back))
    k = np.array(((a[0]-b[1]-c[2], a[1]+b[0], a[2]+c[0], c[1]-b[2]),
                  (a[1]+b[0], b[1]-a[0]-c[2], b[2]+c[1], a[2]-c[0]),
                  (a[2]+c[0], b[2]+c[1], c[2]-a[0]-b[1], b[0]-a[1]),
                  (c[1]-b[2], a[2]-c[0], b[0]-a[1], a[0]+b[1]+c[2])))
    return _unit(np.linalg.eigh(k)[1][:, -1], "orientation")


class DesktopOrbit:
    """Finite target/radius/unit-quaternion camera, with exact initial reset.

    ``zoom`` clamps distance to [min_distance, max_distance] (metres), default
    [.02, 4.] for the existing box views and their .01/5 m clipping planes.
    Invalid input is rejected before changing any camera state. Free local-axis
    orbit deliberately permits crossing the overhead pole and going upside-down.
    """

    def __init__(self, eye, target, up, *, min_distance=.02, max_distance=4.):
        eye, target, up = (_vector(value, name) for value, name in
                           ((eye, "eye"), (target, "target"), (up, "up")))
        minimum = _real(min_distance, "min_distance")
        maximum = _real(max_distance, "max_distance")
        if not 0 < minimum <= maximum:
            raise ValueError("distance limits must satisfy 0 < min <= max")
        with np.errstate(over="ignore", invalid="ignore"):
            offset = eye - target
        distance = hypot(*offset)
        if not minimum <= distance <= maximum:
            raise ValueError("initial eye-target distance is outside the finite limits")
        back = _unit(offset, "eye-target")
        up = _unit(up, "up")
        right = _unit(np.cross(up, back), "up cross eye-target")
        orientation = _orientation(right, np.cross(back, right), back)
        self._normalize_basis = False
        self._minimum, self._maximum = minimum, maximum
        self._initial = (eye.copy(), target.copy(), distance, orientation.copy())
        self.reset()

    @classmethod
    def from_preset(cls, name, **limits):
        if not isinstance(name, str) or name not in _PRESETS:
            raise ValueError("preset must be overview or overhead")
        return cls(*_PRESETS[name], **limits)

    @classmethod
    def from_pose(cls, pose, distance, *, min_distance=.02, max_distance=4.):
        """Use an authored camera pose verbatim as the reset state.

        The orbit target is ``eye - distance * back`` in metres. Camera +Z is
        back. Preserve source roll and XYZW sign, rather than rebuilding a
        look-at orientation. Pose's admitted norm roundoff is normalized only
        in calculation copies; pan/zoom and reset retain the authored quaternion.
        An actual orbit produces a new unit quaternion as in the preset path.
        """
        if not isinstance(pose, Pose):
            raise TypeError("pose must be a Pose")
        # Revalidate the declared immutable value without altering its components.
        pose = Pose(pose.position_m, pose.orientation_xyzw)
        minimum = _real(min_distance, "min_distance")
        maximum = _real(max_distance, "max_distance")
        radius = _real(distance, "distance")
        if not 0 < minimum <= maximum:
            raise ValueError("distance limits must satisfy 0 < min <= max")
        if not minimum <= radius <= maximum:
            raise ValueError("initial distance is outside the finite limits")
        eye = _vector(pose.position_m, "pose position")
        orientation = np.array(pose.orientation_xyzw, dtype=float)
        back = _matrix(_unit(orientation, "pose orientation"))[:, 2]
        with np.errstate(over="ignore", invalid="ignore"):
            target = eye - radius * back
        target = _vector(target, "orbit target")
        with np.errstate(over="ignore", invalid="ignore"):
            represented_offset = eye - target
        represented_distance = hypot(*represented_offset)
        if not isfinite(represented_distance) or represented_distance == 0:
            raise ValueError("eye-target distance is not representable or collapses")
        orbit = cls.__new__(cls)
        orbit._normalize_basis = True
        orbit._minimum, orbit._maximum = minimum, maximum
        orbit._initial = (eye.copy(), target.copy(), radius, orientation.copy())
        orbit.reset()
        return orbit

    def _rotation(self):
        # Preserve the original preset arithmetic; authored poses can carry the
        # small quaternion norm error admitted by the public Pose contract.
        orientation = (_unit(self._orientation, "orientation")
                       if self._normalize_basis else self._orientation)
        return _matrix(orientation)

    @property
    def eye(self):
        return tuple(float(x) for x in self._eye)

    @property
    def target(self):
        return tuple(float(x) for x in self._target)

    @property
    def up(self):
        return tuple(float(x) for x in self._rotation()[:, 1])

    @property
    def right(self):
        return tuple(float(x) for x in self._rotation()[:, 0])

    @property
    def distance(self):
        return self._distance

    @property
    def pose(self):
        return Pose(self.eye, tuple(float(x) for x in self._orientation))

    def reset(self):
        eye, target, distance, orientation = self._initial
        self._eye, self._target = eye.copy(), target.copy()
        self._distance, self._orientation = distance, orientation.copy()

    def orbit(self, yaw_rad, pitch_rad):
        yaw = _real(yaw_rad, "yaw_rad") / 2
        pitch = _real(pitch_rad, "pitch_rad") / 2
        if yaw == 0 and pitch == 0:
            return
        delta = _multiply(np.array((0., sin(yaw), 0., cos(yaw))),
                          np.array((sin(pitch), 0., 0., cos(pitch))))
        orientation = _unit(_multiply(self._orientation, delta), "orientation")
        with np.errstate(over="ignore", invalid="ignore"):
            eye = self._target + self._distance * _matrix(orientation)[:, 2]
        eye = _vector(eye, "orbit eye")
        self._orientation, self._eye = orientation, eye

    def pan(self, right_m, up_m):
        right = _real(right_m, "right_m")
        up = _real(up_m, "up_m")
        if right == 0 and up == 0:
            return
        rotation = self._rotation()
        with np.errstate(over="ignore", invalid="ignore"):
            shift = rotation[:, 0] * right + rotation[:, 1] * up
            eye = self._eye + shift
            target = self._target + shift
        eye, target = _vector(eye, "pan eye"), _vector(target, "pan target")
        self._eye, self._target = eye, target

    def zoom(self, log_factor):
        factor = _real(log_factor, "log_factor")
        if factor == 0:
            return
        proposed = log(self._distance) + factor
        if proposed <= log(self._minimum):
            distance = self._minimum
        elif proposed >= log(self._maximum):
            distance = self._maximum
        else:
            distance = exp(proposed)
        with np.errstate(over="ignore", invalid="ignore"):
            eye = self._target + distance * self._rotation()[:, 2]
        eye = _vector(eye, "zoom eye")
        self._distance, self._eye = distance, eye

    def camera(self, name, frame_key, *, width=960, height=540,
               fx_px=900., fy_px=900., near_m=.01, far_m=5.):
        """Take an immutable exposure with the caller's exact source frame key."""
        return Camera(name, frame_key, self.pose, width, height,
                      fx_px, fy_px, width / 2, height / 2, near_m, far_m)
