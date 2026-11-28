"""FP64 geometric-optics references for validating native dielectric transport.

These routines compute interface power reflectance, ray direction and homogeneous
absorption separately. They are not a renderer, rough BTDF, radiance-throughput
update, opacity operation or post-display compositor. Radiance transport also
needs the transport-mode-dependent eta-squared factor and sampling PDF handling.

Formula references (independent implementation, no copied renderer code):
https://www.pbr-book.org/4ed/Reflection_Models/Specular_Reflection_and_Transmission
https://www.pbr-book.org/4ed/Volume_Scattering/Transmittance
https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_volume
"""

from dataclasses import dataclass
import math
from numbers import Real

from .assets import DielectricMaterial


def _scalar(value, field, *, minimum=0., positive=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f'{field} must be a real number, not bool')
    try:
        result = float(value)
    except (ValueError, OverflowError) as error:
        raise ValueError(f'{field} must be representable as finite FP64') from error
    if not math.isfinite(result) or value < minimum or (positive and value == 0):
        raise ValueError(f'{field} is outside the finite supported range')
    if result == 0 and value != 0:
        raise ValueError(f'{field} underflows FP64')
    return result


def _ior(value, field):
    return _scalar(value, field, minimum=1.)


def _unit(value, field):
    if not isinstance(value, tuple) or len(value) != 3:
        raise TypeError(f'{field} must be a three-component tuple')
    vector = tuple(_scalar(c, f'{field}[{i}]', minimum=-math.inf) for i, c in enumerate(value))
    length = math.hypot(*vector)
    if not math.isclose(length, 1., rel_tol=0., abs_tol=1e-6):
        raise ValueError(f'{field} must be unit length within 1e-6')
    return tuple(c / length for c in vector)


def _dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


def fresnel_dielectric(cos_i, eta_i, eta_t) -> float:
    """Exact unpolarized smooth-interface power reflectance in [0, 1].

    ``cos_i`` is the nonnegative incident angle cosine, in [0, 1]. ``eta_i`` and
    ``eta_t`` are the actual absolute IORs before/after crossing, both finite >=1.
    They are never inferred or swapped from a signed cosine. Equal IOR returns
    zero even at grazing incidence. Critical-angle tangency and TIR return one.
    For a lossless interface transmitted POWER is 1-F; this is not a full BSDF
    or radiance throughput factor. Scale both indices to avoid overflow in sums.
    """
    cosine = _scalar(cos_i, 'cos_i')
    if cosine > 1:
        raise ValueError('cos_i must be in [0, 1]')
    incident = _ior(eta_i, 'eta_i')
    transmitted = _ior(eta_t, 'eta_t')
    if incident == transmitted:
        return 0.
    if cosine == 0:
        return 1.
    sin_i = math.sqrt((1. - cosine) * (1. + cosine))
    sin_t = (incident / transmitted) * sin_i
    if sin_t >= 1:
        return 1.
    cos_t = math.sqrt((1. - sin_t) * (1. + sin_t))
    scale = max(incident, transmitted)
    ni, nt = incident / scale, transmitted / scale
    perpendicular = (ni*cosine - nt*cos_t) / (ni*cosine + nt*cos_t)
    parallel = (nt*cosine - ni*cos_t) / (nt*cosine + ni*cos_t)
    return .5 * (perpendicular*perpendicular + parallel*parallel)


def refract_direction(incident, outward_normal, eta_i, eta_t) -> tuple[float, float, float] | None:
    """Refract a direction OF TRAVEL using an outward geometric surface normal.

    Both vectors are unit tuples, with <=1e-6 length error normalized explicitly.
    The geometric normal is face-forwarded against the incoming ray; eta_i/eta_t
    already describe the ray's current/target media and are NEVER swapped here.
    A shading/bump normal must not decide medium entry or exit. Return None for
    TIR or a critical-angle tangent with F=1 (no transmitted crossing flux).
    Equal IOR returns the normalized incident direction, including at grazing.

    Cross products retain very small tangential components near normal incidence;
    computing sqrt(1-dot(i,n)^2) would lose them before multiplication by a large
    IOR ratio. The function does not update any medium stack.
    """
    direction = _unit(incident, 'incident')
    normal = _unit(outward_normal, 'outward_normal')
    ni, nt = _ior(eta_i, 'eta_i'), _ior(eta_t, 'eta_t')
    if ni == nt:
        return direction
    if _dot(direction, normal) > 0:
        normal = tuple(-c for c in normal)
    cross = _cross(normal, direction)
    sin_i = math.hypot(*cross)
    if sin_i == 0:
        return tuple(-c for c in normal)
    sin_t = (ni / nt) * sin_i
    if sin_t >= 1:
        return None
    cos_t = math.sqrt((1. - sin_t) * (1. + sin_t))
    tangent = _cross(cross, normal)
    vector = tuple(sin_t * (c / sin_i) - cos_t * n for c, n in zip(tangent, normal))
    length = math.hypot(*vector)
    return tuple(c / length for c in vector)


def medium_transmittance(material: DielectricMaterial, distance_m) -> tuple[float, float, float]:
    """Homogeneous absorption over an actual world-space segment, before display.

    T_c(d) = attenuation_color[c] ** (d / attenuation_distance). None reference
    distance means unattenuating. Zero segment length returns one, including a
    black medium. Zero color with positive distance returns zero. Thin walls have
    no volume attenuation by the material contract. Surface ``transmission`` and
    Fresnel are deliberately not multiplied here.

    The log-domain evaluation computes the distance ratio FIRST. This avoids
    intermediate overflow for, e.g., log(color)*1e308/1e308. Infinite ratio means
    zero for every strictly absorbing representable FP64 channel; white stays
    one. Extreme exponent underflow to zero is the physical opaque limit, not NaN.
    """
    if not isinstance(material, DielectricMaterial):
        raise TypeError('material must be DielectricMaterial')
    distance = _scalar(distance_m, 'distance_m')
    if distance == 0 or material.attenuation_distance is None:
        return (1., 1., 1.)
    reference = _scalar(material.attenuation_distance, 'attenuation_distance', positive=True)
    ratio = distance / reference
    result = []
    for index, component in enumerate(material.attenuation_color):
        color = _scalar(component, f'attenuation_color[{index}]')
        if color == 0:
            result.append(0.)
        elif color == 1:
            result.append(1.)
        else:
            result.append(math.exp(math.log(color) * ratio))
    return tuple(result)


def _boundary_id(value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError('boundary_id must be a positive integer instance identity')
    if value <= 0:
        raise ValueError('boundary_id must be positive')


@dataclass(frozen=True, slots=True)
class MediumLayer:
    """One crossed solid boundary, identified by instance (not material id)."""

    boundary_id: int
    material: DielectricMaterial

    def __post_init__(self):
        _boundary_id(self.boundary_id)
        if not isinstance(self.material, DielectricMaterial):
            raise TypeError('material must be DielectricMaterial')
        if self.material.thin_walled:
            raise ValueError('a thin wall has no stack interior')


@dataclass(frozen=True, slots=True)
class MediumTransition:
    """Proposed transmission state; reflection or TIR must not commit it."""

    eta_i: float
    eta_t: float
    stack_after: 'MediumStack'


@dataclass(frozen=True, slots=True)
class MediumStack:
    """Small strict nested-boundary reference, not automatic point containment.

    Seed ``layers`` in outer-to-inner order for an immersed camera. Entry must
    match the current IOR to the material's declared exterior IOR exactly after
    FP64 conversion. Exit must match the top instance AND material. Duplicate,
    overlapping/non-LIFO or unseeded exits fail; no heuristic stack repair occurs.
    Only successful transmission adopts ``transition(...).stack_after``. Root
    exterior has an IOR only; absorbing camera media require an explicit layer.
    """

    exterior_ior: float = 1.
    layers: tuple[MediumLayer, ...] = ()

    def __post_init__(self):
        current = _ior(self.exterior_ior, 'exterior_ior')
        if not isinstance(self.layers, tuple):
            raise TypeError('layers must be an immutable outer-to-inner tuple')
        identities = set()
        for layer in self.layers:
            if not isinstance(layer, MediumLayer):
                raise TypeError('every layer must be MediumLayer')
            if layer.boundary_id in identities:
                raise ValueError('duplicate boundary_id in medium stack')
            identities.add(layer.boundary_id)
            if _ior(layer.material.exterior_ior, 'material.exterior_ior') != current:
                raise ValueError('declared exterior IOR does not match current medium')
            current = _ior(layer.material.ior, 'material.ior')

    @property
    def current_ior(self) -> float:
        return float(self.layers[-1].material.ior if self.layers else self.exterior_ior)

    @property
    def current_material(self) -> DielectricMaterial | None:
        return self.layers[-1].material if self.layers else None

    def transition(self, boundary_id: int, material: DielectricMaterial, *, entering: bool) -> MediumTransition:
        """Propose entry/exit without mutating the current path state."""
        layer = MediumLayer(boundary_id, material)
        if type(entering) is not bool:
            raise TypeError('entering must be bool, derived from a geometric normal')
        if entering:
            after = MediumStack(self.exterior_ior, self.layers + (layer,))
        else:
            if not self.layers:
                raise ValueError('unseeded medium exit: explicitly seed an immersed camera')
            if self.layers[-1] != layer:
                raise ValueError('non-LIFO medium exit or mismatched boundary material')
            after = MediumStack(self.exterior_ior, self.layers[:-1])
        return MediumTransition(self.current_ior, after.current_ior, after)
