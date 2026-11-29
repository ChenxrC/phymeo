"""Optional native ABI1 upload of explicit linear FP32 semantic mip atlases.

Old RGBA8 TextureUpload/NormalUpload objects are decoded only as cold inputs;
no existing upload export or shader is made to reinterpret the new layout.
"""
import ctypes as ct
from dataclasses import dataclass
import hashlib

from ..texture_data import TextureData
from ..texture_filtering import color_mips, normal_mips, mip_atlas
from . import BackendUnavailableError, UnsupportedRequestError
from ._native_texture import ResidentUV


class FilteredConfig(ct.Structure):
    _fields_ = [(n, ct.c_uint32) for n in ('abi_version', 'kind', 'array_width', 'array_height',
                'texture_count', 'mip_count', 'max_anisotropy', 'reserved')]


class FilteredTexture(ct.Structure):
    _fields_ = [(n, ct.c_uint32) for n in ('width', 'height', 'first_mip', 'mip_count')]


class FilteredMip(ct.Structure):
    _fields_ = [(n, ct.c_uint32) for n in ('x', 'y', 'width', 'height')]


class FilteringInfo(ct.Structure):
    _fields_ = [(n, ct.c_uint32) for n in ('filtering_abi_version', 'supported', 'enabled', 'color_loaded',
                'normal_loaded', 'max_anisotropy', 'mip_records', 'last_conservative_footprints')] + [
                (n, ct.c_uint64) for n in ('color_bytes', 'normal_bytes', 'metadata_bytes', 'upload_calls')]


@dataclass(frozen=True)
class FilteredUpload:
    config: object
    records: object
    mips: object
    rgba: object
    uv: object
    slots: object
    diagnostics: dict


def validate_filtering(mode, anisotropy):
    if mode not in ('legacy', 'footprint'):
        raise UnsupportedRequestError("texture_filtering must be 'legacy' or 'footprint'")
    if type(anisotropy) is not int or anisotropy not in (1, 2, 4, 8, 16):
        raise UnsupportedRequestError('texture_max_anisotropy must be 1/2/4/8/16')


def filtered_upload(source, *, normals=False, max_anisotropy=8):
    """Convert validated legacy cold-source texels; returned upload owns all data."""
    validate_filtering('footprint', max_anisotropy)
    if source is None:
        return None
    chains = []
    for record in source.records:
        start, size = record.first_byte, record.width * record.height * 4
        raw = bytes(source.rgba[start:start + size])
        rgb = bytes(v for p in range(record.width * record.height) for v in raw[4 * p:4 * p + 3])
        image = TextureData(record.width, record.height, rgb, hashlib.sha256(rgb).hexdigest())
        if normals:
            chains.append(normal_mips(image))
        else:
            rough = None
            if record.reserved:
                rr = bytes(v for p in range(record.width * record.height) for v in (raw[4 * p + 3],) * 3)
                rough = TextureData(record.width, record.height, rr, hashlib.sha256(rr).hexdigest())
            chains.append(color_mips(image, rough, channel='g'))
    try:
        atlas = mip_atlas(chains)
    except ValueError as e:
        raise UnsupportedRequestError(str(e)) from e
    count = sum(len(c.levels) for c in chains)
    records = (FilteredTexture * len(chains))()
    mips = (FilteredMip * count)()
    cursor = 0
    for i, (chain, rects) in enumerate(zip(chains, atlas.rectangles, strict=True)):
        first = chain.levels[0]
        records[i] = FilteredTexture(first.width, first.height, cursor, len(chain.levels))
        for rect in rects:
            mips[cursor] = FilteredMip(*rect)
            cursor += 1
    # from_buffer_copy owns aligned float storage and preserves FP32 bytes.
    rgba = (ct.c_float * (len(atlas.rgba32f) // 4)).from_buffer_copy(atlas.rgba32f)
    config = FilteredConfig(1, int(normals), atlas.width, atlas.height, atlas.layers, count, max_anisotropy, 0)
    diagnostics = dict(source.diagnostics, filtering_abi_version=1, semantic=atlas.semantic,
        logical_mip_levels=[len(c.levels) for c in chains], mip_rectangles=atlas.rectangles,
        array_width=atlas.width, array_height=atlas.height, array_layers=atlas.layers,
        atlas_bytes=len(atlas.rgba32f), atlas_sha256=hashlib.sha256(atlas.rgba32f).hexdigest(),
        image_encoding='RGBA32F linear semantic data; no hardware sRGB transfer',
        sampler='explicit logical trilinear mip rectangles with independent periodic guards',
        roughness='A = mean linear roughness-map factor^4; alpha-squared parameter moment, not a GGX second moment',
        max_anisotropy=max_anisotropy)
    return FilteredUpload(config, records, mips, rgba, source.uv, source.slots, diagnostics)


def bind_filtering(device):
    lib = device._lib
    device._filtering_setter = getattr(lib, 'pr_resident_set_filtered_maps', None)
    device._filtering_getter = getattr(lib, 'pr_resident_filtering_info', None)
    if tuple(map(ct.sizeof, (FilteredConfig, FilteredTexture, FilteredMip, FilteringInfo))) != (32, 16, 16, 64):
        raise BackendUnavailableError('filtered texture ABI structure size mismatch')
    if device._filtering_setter is not None:
        device._filtering_setter.argtypes = [ct.c_void_p, ct.POINTER(FilteredConfig), ct.POINTER(FilteredTexture),
            ct.POINTER(FilteredMip), ct.POINTER(ct.c_float), ct.c_size_t, ct.POINTER(ResidentUV), ct.c_uint32,
            ct.POINTER(ct.c_uint32), ct.c_uint32]
        device._filtering_setter.restype = ct.c_int
    if device._filtering_getter is not None:
        device._filtering_getter.argtypes = [ct.c_void_p, ct.POINTER(FilteringInfo)]
        device._filtering_getter.restype = ct.c_int


def query_filtering(device):
    getter = getattr(device, '_filtering_getter', None)
    if getter is None or not device._handle:
        return None
    value = FilteringInfo()
    if getter(device._handle, ct.byref(value)):
        raise RuntimeError(device._error())
    if value.filtering_abi_version != 1:
        raise RuntimeError('unsupported filtering info ABI')
    return {n: int(getattr(value, n)) for n, _ in FilteringInfo._fields_}


def set_filtered_maps(device, upload):
    if not isinstance(upload, FilteredUpload):
        raise TypeError('filtered upload requires FilteredUpload')
    if not device._handle or not device._uploaded or device._has_captured:
        raise RuntimeError('filtered maps require open geometry before captures')
    setter = getattr(device, '_filtering_setter', None)
    if setter is None:
        raise BackendUnavailableError('native filtered-map ABI1 export unavailable')
    info = query_filtering(device)
    if not info or not info['supported']:
        raise BackendUnavailableError('native shader lacks footprint-filtering ABI1')
    if setter(device._handle, ct.byref(upload.config), upload.records, upload.mips,
              upload.rgba, ct.sizeof(upload.rgba), upload.uv, len(upload.uv), upload.slots, len(upload.slots)):
        raise RuntimeError(device._error())
