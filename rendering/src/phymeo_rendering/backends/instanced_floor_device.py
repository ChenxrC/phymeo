"""Select a discrete Vulkan adapter and resolve the indexed-instancing runtime."""
from dataclasses import dataclass
import ctypes
import os
from pathlib import Path
import sys

from phymeo_rendering.studio_device import StudioDeviceError, VULKAN_1_1, inspect_vulkan


_DEFAULT_BUILD = Path(__file__).resolve().parents[4] / 'artifacts/rendering/instanced-floor/build'
_CMAKE_CONFIGS = ('Release', 'RelWithDebInfo', 'MinSizeRel', 'Debug')


@dataclass(frozen=True)
class DiscreteDevice:
    index: int
    name: str
    vendor_id: int
    device_uuid: str | None

    def verify_opened(self, info):
        """Check properties read back from the actual indexed renderer's Vulkan context."""
        native_uuid = info.get('device_uuid')
        if (info.get('device_type') != 2 or info.get('device_name') != self.name
                or info.get('vendor_id') != self.vendor_id
                or (native_uuid and self.device_uuid and native_uuid != self.device_uuid)):
            raise StudioDeviceError('device', f'Opened Vulkan device differs from selected '
                                    f'discrete adapter {self.index} ({self.name})', info)


def select_discrete_device(device_index=None, *, device_uuid=None):
    """Select a Vulkan 1.1 discrete GPU by loader identity; keep its physical index."""
    if device_index is not None and (type(device_index) is not int or device_index < 0):
        raise ValueError('device_index must be a nonnegative integer')
    inventory = inspect_vulkan()
    candidates = [a for a in inventory['adapters']
                  if a['type'] == 'discrete' and a['api_version'] >= VULKAN_1_1
                  and (device_index is None or device_index == a['index'])
                  and (device_uuid is None or a.get('device_uuid') == device_uuid)]
    if not candidates:
        available = ', '.join(f"{a['index']}={a['name']} ({a['type']})"
                              for a in inventory['adapters'])
        requested = '' if device_index is None else f' at index {device_index}'
        if device_uuid is not None:
            requested += f' matching CUDA UUID {device_uuid}'
        raise StudioDeviceError('device', f'No Vulkan 1.1 discrete GPU{requested}. '
                                f'Enumerated adapters: {available or "none"}', inventory)
    adapter = min(candidates, key=lambda a: a['index'])
    return DiscreteDevice(adapter['index'], adapter['name'], adapter['vendor_id'],
                          adapter.get('device_uuid'))


def _shader_abi(binary):
    library = ctypes.CDLL(str(binary))
    version = getattr(library, 'floor_shader_abi_version', None)
    if version is None:
        if hasattr(library, 'floor_set_shadow_region'):
            raise RuntimeError(f'Unversioned development shadow layout in {binary}. '
                               'Rebuild the floor library and its matching shaders.')
        return 1  # Original DLLs used fixed lighting and unversioned shaders.
    version.argtypes, version.restype = (), ctypes.c_uint32
    return version()


def resolve_floor_runtime(library=None, shader_directory=None, *, shared=False):
    """Resolve CLI/env overrides or the checkout's CMake build and its SPIR-V."""
    explicit = library if library is not None else os.environ.get('PHYVIEW_FLOOR_LIBRARY')
    if explicit is None:
        name = {'win32': 'phymeo_floor.dll', 'darwin': 'libphymeo_floor.dylib'}.get(
            sys.platform, 'libphymeo_floor.so')
        builds = [_DEFAULT_BUILD, *(_DEFAULT_BUILD / config for config in _CMAKE_CONFIGS)]
        candidates = [folder / name for folder in builds]
        binary = next((path for path in candidates if path.is_file()), candidates[0])
    else:
        binary = Path(explicit).expanduser()
    if not binary.is_file():
        raise FileNotFoundError(f'Indexed Vulkan renderer missing: {binary}. Build '
                                'rendering/native/instanced_floor or set PHYVIEW_FLOOR_LIBRARY.')
    binary = binary.resolve()
    shader_override = shader_directory if shader_directory is not None else os.environ.get('PHYMEO_FLOOR_SHADER_DIR')
    if shader_override is not None:
        roots = [Path(shader_override).expanduser().resolve()]
    else:
        roots = [binary.parent]
        if sys.platform == 'win32' and binary.parent.name in _CMAKE_CONFIGS:
            roots.append(binary.parent.parent)
    abi = _shader_abi(binary)
    if abi not in (1, 2):
        raise RuntimeError(f'Unsupported floor shader ABI {abi} in {binary}')
    prefix = 'v2_' if abi == 2 else ''
    basic = ('floor.vert.spv', prefix+'floor.frag.spv', prefix+'floor_shadow.vert.spv')
    required = basic + ('shared_floor.vert.spv', prefix+'shared_floor_shadow.vert.spv') if shared else basic
    # The C++ loader selects one directory using the matching basic set before
    # it checks the shared variants. Never combine files across installations.
    root = next((r for r in roots if all((r / name).is_file() for name in basic)), roots[-1])
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f'Floor shader ABI {abi} missing in {root}: {", ".join(missing)}. '
                                'Build floor_shaders or select the complete set with PHYMEO_FLOOR_SHADER_DIR.')
    return binary, root
