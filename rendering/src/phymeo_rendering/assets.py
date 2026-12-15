"""Static visual resources shared by scene instances."""

from dataclasses import dataclass, field
from math import isfinite
from numbers import Real
from typing import ClassVar


def _validate_text(value: object, field: str, asset: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{asset}.{field} must be a string")
    if not value.strip():
        raise ValueError(f"{asset}.{field} must not be blank")


def _validate_unit_interval(value: object, field: str, asset: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{asset}.{field} must be a real number, not bool")
    # This rejects NaN and infinities as well as out-of-range finite values,
    # without a float conversion that could overflow for a large integer.
    if not 0 <= value <= 1:
        raise ValueError(f"{asset}.{field} must be finite and in [0, 1]")


@dataclass(frozen=True, slots=True)
class Mesh:
    """Visual mesh URI, authored in metres in its local coordinate frame.

    Identity and URI are nonblank strings retained verbatim. Construction
    declares a resource; it does not resolve the URI or access the resource.
    """

    id: str
    uri: str

    def __post_init__(self) -> None:
        asset = f"Mesh {self.id!r}"
        _validate_text(self.id, "id", asset)
        _validate_text(self.uri, "uri", asset)


@dataclass(frozen=True, slots=True)
class Material:
    """Opaque metallic-roughness material; base color is linear RGB.

    Color is an immutable three-tuple. Color components, metallic and
    roughness are finite real numbers in [0, 1], excluding bool. Validation
    preserves values without clamping, float coercion or color conversion.
    """

    id: str
    base_color: tuple[float, float, float]
    metallic: float
    roughness: float
    # Default surface values are class constants, outside the four-field material schema.
    coat_weight: ClassVar[float] = 0.0
    coat_roughness: ClassVar[float] = 0.03

    def __post_init__(self) -> None:
        asset = f"Material {self.id!r}"
        _validate_text(self.id, "id", asset)
        if not isinstance(self.base_color, tuple):
            raise TypeError(f"{asset}.base_color must be an immutable tuple")
        if len(self.base_color) != 3:
            raise ValueError(f"{asset}.base_color must have exactly 3 components")
        for index, component in enumerate(self.base_color):
            _validate_unit_interval(component, f"base_color[{index}]", asset)
        _validate_unit_interval(self.metallic, "metallic", asset)
        _validate_unit_interval(self.roughness, "roughness", asset)


@dataclass(frozen=True, slots=True)
class TextureMap:
    """Opaque RGB image pinned by its original file bytes.

    The declaration does not read the image or import Pillow. Sampling is repeat
    with bilinear filtering, with (0, 0) at the top left as in glTF. This first
    contract has no alpha blending, UV transform or sampler override. Color maps
    use sRGB; normal and roughness maps interpret the stored bytes as linear data.
    """

    uri: str
    sha256: str

    def __post_init__(self) -> None:
        _validate_text(self.uri, "uri", "TextureMap")
        if (not isinstance(self.sha256, str) or len(self.sha256) != 64
                or any(char not in "0123456789abcdef" for char in self.sha256)):
            raise ValueError("TextureMap.sha256 must be a lowercase SHA256 hex digest")


@dataclass(frozen=True, slots=True)
class TextureChannel:
    """One linear data channel of an image, on the mesh's primary UV set."""

    image: TextureMap
    channel: str = "r"

    def __post_init__(self) -> None:
        if not isinstance(self.image, TextureMap):
            raise TypeError("TextureChannel.image must be a TextureMap")
        if self.channel not in ("r", "g", "b"):
            raise ValueError("TextureChannel.channel must be r, g or b")


@dataclass(frozen=True, slots=True)
class TexturedMaterial(Material):
    """UV maps: sRGB color, linear roughness and linear tangent-space normals.

    normal_map uses glTF +Y, normalize(2*c-1), with fixed strength one. It changes
    shading only. Backends must explicitly support it; unsupported inputs fail.
    The optional field is last to preserve existing positional construction.
    """

    base_color_map: TextureMap | None = None
    roughness_map: TextureChannel | None = None
    normal_map: TextureMap | None = None

    @property
    def has_maps(self) -> bool:
        return any(x is not None for x in (self.base_color_map, self.roughness_map, self.normal_map))

    def __post_init__(self) -> None:
        Material.__post_init__(self)
        if self.normal_map is not None and not isinstance(self.normal_map, TextureMap):
            raise TypeError(f"Material {self.id!r}.normal_map must be a TextureMap")
        if not self.has_maps and not isinstance(self, CoatedMaterial):
            raise TypeError(f"Material {self.id!r} needs a color, roughness or normal texture")
        if self.base_color_map is not None and not isinstance(self.base_color_map, TextureMap):
            raise TypeError(f"Material {self.id!r}.base_color_map must be a TextureMap")
        if self.roughness_map is not None and not isinstance(self.roughness_map, TextureChannel):
            raise TypeError(f"Material {self.id!r}.roughness_map must be a TextureChannel")


@dataclass(frozen=True, slots=True, kw_only=True)
class CoatedMaterial(TexturedMaterial):
    """Opaque base plus an IOR 1.5 dielectric coat. All texture maps are optional.

    The independent coat weight and perceptual roughness are in [0, 1].
    Untextured paint needs no mesh UVs. The base retains its usual metallic,
    roughness and color, and textured forms use the same maps as TexturedMaterial.
    """

    coat_weight: float = field(kw_only=True)
    coat_roughness: float = field(default=.03, kw_only=True)

    def __post_init__(self) -> None:
        TexturedMaterial.__post_init__(self)
        asset = f"CoatedMaterial {self.id!r}"
        _validate_unit_interval(self.coat_weight, "coat_weight", asset)
        _validate_unit_interval(self.coat_roughness, "coat_roughness", asset)


@dataclass(frozen=True, slots=True, kw_only=True)
class DielectricMaterial(Material):
    """Declared nonmetallic transmissive surface and homogeneous interior.

    The four inherited positional arguments remain unchanged. New coefficients
    are keyword-only and retained without clamping or coercion. ``ior`` and
    ``exterior_ior`` are finite absolute refractive indices >= 1 (the glTF IOR=0
    specular-glossiness compatibility mode is not a physical dielectric).

    ``transmission`` weights light entering the surface, after Fresnel reflection;
    it is independent of geometric coverage. ``attenuation_color`` is linear RGB
    transmittance after ``attenuation_distance`` metres. A distance of ``None``
    denotes an unattenuating interior, rather than a magic large distance.
    Volume distances come from geometry, never this reference distance.

    Thin walls have no interior medium or volume absorption. Solid boundaries use
    ``medium_id`` or, when omitted, the material id as their interior identity.
    Declaring this type does not imply backend support: unsupported backends must
    reject a bound dielectric rather than silently render it as an opaque surface.
    """

    transmission: float = 1.0
    ior: float = 1.5
    exterior_ior: float = 1.0
    attenuation_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    attenuation_distance: float | None = None
    thin_walled: bool = False
    medium_id: str | None = None

    def __post_init__(self) -> None:
        Material.__post_init__(self)
        asset = f"DielectricMaterial {self.id!r}"
        if self.metallic != 0:
            raise ValueError(f"{asset}.metallic must be zero for a dielectric")
        _validate_unit_interval(self.transmission, 'transmission', asset)
        for field in ('ior', 'exterior_ior', 'attenuation_distance'):
            value = getattr(self, field)
            if field == 'attenuation_distance' and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{asset}.{field} must be a real number, not bool")
            try:
                finite = isfinite(value)
            except OverflowError:
                finite = False
            valid_range = value > 0 if field == 'attenuation_distance' else value >= 1
            if not finite or not valid_range:
                bound = 'positive metres or None' if field == 'attenuation_distance' else '>= 1'
                raise ValueError(f"{asset}.{field} must be finite and {bound}")
        if not isinstance(self.attenuation_color, tuple):
            raise TypeError(f"{asset}.attenuation_color must be an immutable tuple")
        if len(self.attenuation_color) != 3:
            raise ValueError(f"{asset}.attenuation_color must have exactly 3 components")
        for index, value in enumerate(self.attenuation_color):
            _validate_unit_interval(value, f'attenuation_color[{index}]', asset)
        if type(self.thin_walled) is not bool:
            raise TypeError(f"{asset}.thin_walled must be bool")
        if self.medium_id is not None:
            _validate_text(self.medium_id, 'medium_id', asset)
        if self.thin_walled and (self.medium_id is not None
                                or self.attenuation_distance is not None
                                or self.attenuation_color != (1, 1, 1)):
            raise ValueError(f"{asset}: thin walls cannot declare an interior medium or volume absorption")

    @property
    def interior_medium_id(self) -> str | None:
        """Homogeneous interior identity, absent for a thin wall."""
        return None if self.thin_walled else self.medium_id or self.id
