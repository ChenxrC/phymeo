"""Coefficient-only glTF dielectric interchange, without file or texture I/O.

Supported fields follow KHR_materials_transmission, KHR_materials_ior and
KHR_materials_volume. This is deliberately not a general glTF loader. Appearance
inputs outside this subset (including textures, alpha coverage and additional
extensions) fail explicitly, so a caller cannot mistake a lossy approximation
for an imported material. Exterior IOR and medium identity are Phymeo context,
not invented glTF extension fields.

Specifications:
https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_transmission
https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_ior
https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_volume
"""

from math import isfinite
from numbers import Real

from .assets import DielectricMaterial

_TRANSMISSION = 'KHR_materials_transmission'
_IOR = 'KHR_materials_ior'
_VOLUME = 'KHR_materials_volume'


def _object(value, allowed, field):
    if not isinstance(value, dict):
        raise TypeError(f'{field} must be a JSON object')
    unsupported = set(value) - set(allowed)
    if unsupported:
        raise ValueError(f'{field} unsupported fields: {sorted(map(str, unsupported))}')
    return value


def _number(value, field, *, minimum=0, strictly_positive=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f'{field} must be a real number, not bool')
    try:
        finite = isfinite(value)
    except OverflowError:
        finite = False
    if not finite or value < minimum or (strictly_positive and value == 0):
        raise ValueError(f'{field} must be finite and in the supported positive range')
    return value


def _json_number(value):
    result = float(value)
    if result == 0 and value != 0:
        raise ValueError('glTF coefficient underflows a JSON floating-point number')
    return result


def dielectric_to_gltf(material: DielectricMaterial, *, thickness_factor=None) -> dict:
    """Export the supported glTF material object (not an entire glTF asset).

    A solid requires an explicit positive mesh-local metre ``thickness_factor``
    for raster interchange. It enables volume behavior and is only an estimate;
    ray tracing must derive actual optical distance from the closed mesh. Thin
    walls accept only no thickness or zero. Infinite attenuation is represented
    by omitting attenuationDistance, as required for strict JSON.

    glTF assumes an exterior IOR of one and has no medium identity field. Export
    rejects different exterior IOR or an explicitly assigned medium_id instead
    of silently discarding their meaning. Keep those in a separate scene manifest.
    """
    if not isinstance(material, DielectricMaterial):
        raise TypeError('material must be DielectricMaterial')
    if material.exterior_ior != 1:
        raise ValueError('glTF material subset cannot represent exterior_ior != 1')
    if material.medium_id is not None:
        raise ValueError('glTF material subset cannot represent an explicit medium_id')
    if thickness_factor is not None:
        _number(thickness_factor, 'thickness_factor')
    if material.thin_walled:
        if thickness_factor not in (None, 0):
            raise ValueError('thin walls require thickness_factor zero or None')
    elif thickness_factor is None or thickness_factor <= 0:
        raise ValueError('solid dielectric export requires a positive thickness_factor')
    extensions = {
        _TRANSMISSION: {'transmissionFactor': _json_number(material.transmission)},
        _IOR: {'ior': _json_number(material.ior)},
    }
    if not material.thin_walled:
        volume = {
            'thicknessFactor': _json_number(thickness_factor),
            'attenuationColor': list(map(_json_number, material.attenuation_color)),
        }
        if material.attenuation_distance is not None:
            volume['attenuationDistance'] = _json_number(material.attenuation_distance)
        extensions[_VOLUME] = volume
    return {
        'name': material.id,
        'alphaMode': 'OPAQUE',
        'pbrMetallicRoughness': {
            'baseColorFactor': [*map(_json_number, material.base_color), 1.0],
            'metallicFactor': 0.0,
            'roughnessFactor': _json_number(material.roughness),
        },
        'extensions': extensions,
    }


def dielectric_from_gltf(document: dict, *, id: str, exterior_ior=1.0,
                         medium_id: str | None = None) -> DielectricMaterial:
    """Import a coefficient-only material, with explicit Phymeo scene context.

    Nonzero volume thickness selects a solid boundary. Its value is not retained
    as an optical distance: native volume distances must be computed from the
    actual mesh. No volume, or thickness zero, denotes an infinitely thin wall.
    Missing attenuationDistance becomes None (unattenuating), not +Infinity.
    """
    document = _object(document, ('name', 'alphaMode', 'doubleSided',
                                 'pbrMetallicRoughness', 'extensions'), 'material')
    if document.get('alphaMode', 'OPAQUE') != 'OPAQUE':
        raise ValueError('alpha coverage is outside the dielectric glTF subset')
    if type(document.get('doubleSided', False)) is not bool:
        raise TypeError('doubleSided must be bool')
    if document.get('doubleSided', False):
        raise ValueError('doubleSided is outside the dielectric glTF subset')
    pbr = _object(document.get('pbrMetallicRoughness', {}),
                  ('baseColorFactor', 'metallicFactor', 'roughnessFactor'), 'pbrMetallicRoughness')
    color = pbr.get('baseColorFactor', [1.0, 1.0, 1.0, 1.0])
    if not isinstance(color, (list, tuple)) or len(color) != 4:
        raise TypeError('baseColorFactor must have four components')
    _number(color[3], 'baseColorFactor[3]')
    if color[3] != 1:
        raise ValueError('baseColorFactor alpha coverage must be one')
    ext = _object(document.get('extensions', {}), (_TRANSMISSION, _IOR, _VOLUME), 'extensions')
    transmission = _object(ext.get(_TRANSMISSION, {}), ('transmissionFactor',), _TRANSMISSION)
    ior = _object(ext.get(_IOR, {}), ('ior',), _IOR)
    volume = _object(ext.get(_VOLUME, {}),
                     ('thicknessFactor', 'attenuationColor', 'attenuationDistance'), _VOLUME)
    thickness = _number(volume.get('thicknessFactor', 0), 'thicknessFactor')
    if 'attenuationDistance' in volume:
        _number(volume['attenuationDistance'], 'attenuationDistance', strictly_positive=True)
    attenuation = volume.get('attenuationColor', [1.0, 1.0, 1.0])
    if not isinstance(attenuation, (tuple, list)):
        raise TypeError('attenuationColor must have three components')
    return DielectricMaterial(
        id, tuple(color[:3]), pbr.get('metallicFactor', 1.0), pbr.get('roughnessFactor', 1.0),
        transmission=transmission.get('transmissionFactor', 0.0), ior=ior.get('ior', 1.5),
        exterior_ior=exterior_ior, attenuation_color=tuple(attenuation),
        attenuation_distance=volume.get('attenuationDistance'),
        thin_walled=thickness == 0, medium_id=medium_id,
    )
