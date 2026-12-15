"""Map measured opaque surface parameters to the existing metallic-roughness model.

No spectral integration is performed. Use effective optical constants for
each linear RGB channel. The native renderer continues to use Schlick angular
dependence and an IOR 1.5 neutral clearcoat.
"""

from .assets import CoatedMaterial, Material, TexturedMaterial
from .dielectric_optics import _ior, _scalar, fresnel_dielectric


def conductor_f0(eta, k, *, exterior_ior=1.0) -> tuple[float, float, float]:
    """Return smooth-interface linear RGB power reflectance at normal incidence.

    eta and k are triples of nonnegative absolute refractive indices and
    extinction coefficients for a conductor. Use the result directly as
    Material(..., base_color=..., metallic=1.0, roughness=...). No sRGB
    conversion or tone mapping is applied.
    """
    outside = _ior(exterior_ior, 'exterior_ior')
    for label, values in (('eta', eta), ('k', k)):
        if not isinstance(values, tuple) or len(values) != 3:
            raise TypeError(f'{label} must be a three-component tuple')

    result = []
    for n, absorption in zip(eta, k):
        n = _scalar(n, 'eta')
        absorption = _scalar(absorption, 'k')
        # |(N - outside) / (N + outside)|^2, with N = eta + i*k.
        scale = max(n, absorption, outside)
        a, b, c = n / scale, absorption / scale, outside / scale
        result.append(((a - c)**2 + b*b) / ((a + c)**2 + b*b))
    return tuple(result)


def clearcoat_from_ior(base: Material, *, ior=1.5, weight=1.0, roughness=.03) -> CoatedMaterial:
    """Add a neutral film, matching its weighted normal-incidence F0 in air.

    This matches only the layer's normal-incidence reflectance parameter.
    Angular falloff and transmission into the base keep the native IOR 1.5
    approximation. Reject unrepresentable strengths and existing layers.
    Preserve the underlying opaque material and all supplied texture maps.
    """
    if type(base) not in (Material, TexturedMaterial):
        raise TypeError('base must be an uncoated opaque Material or TexturedMaterial')
    strength = _scalar(weight, 'weight')
    if strength > 1:
        raise ValueError('weight must be in [0, 1]')
    f0 = fresnel_dielectric(1., 1., ior)
    reference = fresnel_dielectric(1., 1., 1.5)
    effective = strength * f0 / reference
    if effective > 1:
        raise ValueError('weighted coat F0 exceeds the native clearcoat capacity of 0.04')
    maps = {}
    if isinstance(base, TexturedMaterial):
        maps = dict(base_color_map=base.base_color_map, roughness_map=base.roughness_map,
                    normal_map=base.normal_map)
    return CoatedMaterial(base.id, base.base_color, base.metallic, base.roughness,
                          coat_weight=effective, coat_roughness=roughness, **maps)
