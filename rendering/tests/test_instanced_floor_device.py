"""Discrete device admission and CMake runtime file discovery."""
import ctypes
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from phymeo_rendering.backends import instanced_floor_device as selection


def adapter(index, name, kind, api=selection.VULKAN_1_1):
    return dict(index=index, type=kind, name=name, api_version=api,
                vendor_id=123, device_uuid=f'{index+1:032x}')


class FloorVulkanDeviceTests(unittest.TestCase):
    def test_selects_discrete_type_independently_of_name_vendor_and_order(self):
        adapters = [adapter(4, 'Discrete B', 'discrete'), adapter(0, 'Discrete Pro', 'integrated'),
                    adapter(2, 'Compute A', 'discrete'), adapter(1, 'Legacy', 'discrete', 1 << 22)]
        with patch.object(selection, 'inspect_vulkan', return_value={'adapters': adapters}):
            gpu = selection.select_discrete_device()
            self.assertEqual((gpu.index, gpu.name, gpu.device_uuid),
                             (2, 'Compute A', adapters[2]['device_uuid']))
            self.assertEqual(selection.select_discrete_device(4).index, 4)
            for invalid in (0, 1, 9):
                with self.subTest(invalid=invalid), self.assertRaises(selection.StudioDeviceError):
                    selection.select_discrete_device(invalid)
        info = dict(device_type=2, device_name='Compute A', vendor_id=123, device_uuid=gpu.device_uuid)
        gpu.verify_opened(info)
        for key, wrong in dict(device_type=1, device_name='Other', vendor_id=42,
                               device_uuid=adapters[0]['device_uuid']).items():
            with self.subTest(key=key), self.assertRaises(selection.StudioDeviceError):
                gpu.verify_opened(dict(info, **{key: wrong}))

    def test_rejects_missing_discrete_device_with_inventory(self):
        adapters = [adapter(0, 'On-chip', 'integrated'), adapter(1, 'Reference', 'cpu')]
        with patch.object(selection, 'inspect_vulkan', return_value={'adapters': adapters}):
            with self.assertRaisesRegex(selection.StudioDeviceError, 'On-chip .*Reference'):
                selection.select_discrete_device()
            for index in (True, -1, 1.5, '0'):
                with self.subTest(index=index), self.assertRaises(ValueError):
                    selection.select_discrete_device(index)

    def test_cmake_build_shader_siblings_and_explicit_overrides(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, clear=True):
            root = Path(directory).resolve()
            release = root / 'Release'
            release.mkdir()
            binary = release / 'phymeo_floor.dll'
            binary.touch()
            for shader in ('floor.vert.spv', 'floor.frag.spv', 'floor_shadow.vert.spv'):
                (root / shader).touch()
            with (patch.object(selection, '_DEFAULT_BUILD', root), patch.object(sys, 'platform', 'win32'),
                  patch.object(selection, '_shader_abi', return_value=1)):
                self.assertEqual(selection.resolve_floor_runtime(), (binary, root))
                missing = root / 'absent.dll'
                with patch.dict(os.environ, PHYVIEW_FLOOR_LIBRARY=str(missing)):
                    with self.assertRaises(FileNotFoundError):
                        selection.resolve_floor_runtime()
                    self.assertEqual(selection.resolve_floor_runtime(binary, root), (binary, root))
                with self.assertRaises(FileNotFoundError):
                    selection.resolve_floor_runtime(binary, root / 'missing-shaders')
                with patch.dict(os.environ, PHYVIEW_FLOOR_LIBRARY=str(binary)):
                    self.assertEqual(selection.resolve_floor_runtime(), (binary, root))
                    (root / 'floor_shadow.vert.spv').unlink()
                    with self.assertRaisesRegex(FileNotFoundError, 'floor_shadow.vert.spv'):
                        selection.resolve_floor_runtime()

    def test_shader_abi_admits_matching_receivers_and_casters_only(self):
        old = ('floor.frag.spv', 'floor_shadow.vert.spv', 'shared_floor_shadow.vert.spv')
        new = ('v2_floor.frag.spv', 'v2_floor_shadow.vert.spv', 'v2_shared_floor_shadow.vert.spv')
        with TemporaryDirectory() as directory, patch.dict(os.environ, clear=True):
            root = Path(directory).resolve()
            dll = root / 'renderer'
            dll.touch()
            for name in ('floor.vert.spv', 'shared_floor.vert.spv', *old):
                (root / name).touch()
            with patch.object(selection, '_shader_abi', return_value=2):
                with self.assertRaisesRegex(FileNotFoundError, 'ABI 2.*v2_floor.frag'):
                    selection.resolve_floor_runtime(dll, shared=True)
                for name in new[:2]:
                    (root / name).touch()
                self.assertEqual(selection.resolve_floor_runtime(dll), (dll, root))
                with self.assertRaisesRegex(FileNotFoundError, 'v2_shared_floor_shadow'):
                    selection.resolve_floor_runtime(dll, shared=True)
                (root / new[2]).touch()
                self.assertEqual(selection.resolve_floor_runtime(dll, shared=True), (dll, root))
            with patch.object(selection, '_shader_abi', return_value=1):
                self.assertEqual(selection.resolve_floor_runtime(dll, shared=True), (dll, root))
                (root / old[-1]).unlink()
                with self.assertRaisesRegex(FileNotFoundError, 'shared_floor_shadow.vert.spv'):
                    selection.resolve_floor_runtime(dll, shared=True)

    def test_identifies_released_and_unversioned_development_libraries(self):
        with patch.object(selection.ctypes, 'CDLL', return_value=object()):
            self.assertEqual(selection._shader_abi('old'), 1)
        class UnversionedDevelopmentLibrary:
            floor_set_shadow_region = object()
        with patch.object(selection.ctypes, 'CDLL', return_value=UnversionedDevelopmentLibrary()):
            with self.assertRaisesRegex(RuntimeError, 'Rebuild'):
                selection._shader_abi('experimental')

    @unittest.skipUnless(os.environ.get('PHYMEO_TEST_FLOOR_SHADER_ABI') == '1',
                         'opt in to inspect the built shader package and its native loader')
    def test_built_package_push_constant_offsets_and_direct_mismatch_error(self):
        binary, package = selection.resolve_floor_runtime(shared=True)
        self.assertEqual(selection._shader_abi(binary), 2)

        def push_offsets(shader):
            # SPIR-V 1.x: OpVariable with StorageClass PushConstant (9)
            # identifies the pointer type, whose struct member has Offset (35).
            raw = (package / shader).read_bytes()
            words = struct.unpack(f'<{len(raw)//4}I', raw)
            self.assertEqual(words[0], 0x07230203)
            pointers, push_variables, member_offsets = {}, set(), {}
            i = 5
            while i < len(words):
                count, op = divmod(words[i], 65536)
                self.assertGreater(count, 0)
                self.assertLessEqual(i + count, len(words))
                args = words[i+1:i+count]
                if op == 32:  # OpTypePointer
                    pointers[args[0]] = args[2]
                elif op == 59 and args[2] == 9:  # OpVariable
                    push_variables.add(args[0])
                elif op == 72 and args[2] == 35:  # OpMemberDecorate Offset
                    member_offsets.setdefault(args[0], set()).add(args[3])
                i += count
            return {offset for var in push_variables for offset in member_offsets[pointers[var]]}

        for shader in ('floor.frag.spv', 'floor_shadow.vert.spv', 'shared_floor_shadow.vert.spv'):
            with self.subTest(shader=shader):
                self.assertEqual(push_offsets(shader), set())
                self.assertEqual(push_offsets('v2_' + shader), {64})
        for shader in ('floor.vert.spv', 'shared_floor.vert.spv'):
            self.assertEqual(push_offsets(shader), {0})

        # Call the direct C ABI, bypassing Python discovery. This must fail on
        # the package mismatch before any physical-device lookup is attempted.
        lib = ctypes.CDLL(str(binary))
        lib.floor_create.argtypes = (ctypes.c_uint32,) * 3
        lib.floor_create.restype = ctypes.c_void_p
        lib.floor_error.argtypes, lib.floor_error.restype = (), ctypes.c_char_p
        with TemporaryDirectory() as old_directory, patch.dict(os.environ, PHYMEO_FLOOR_SHADER_DIR=old_directory):
            for name in ('floor.vert.spv', 'floor.frag.spv', 'floor_shadow.vert.spv'):
                (Path(old_directory) / name).touch()
            self.assertFalse(lib.floor_create(0xffffffff, 1, 1))
            self.assertIn(b'ABI 2 requires', lib.floor_error())


if __name__ == '__main__':
    unittest.main()
