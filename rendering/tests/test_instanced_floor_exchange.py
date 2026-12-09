"""Exercise native floor instance sharing separately from physics and the GUI."""
import os
import json
import unittest
from unittest.mock import patch

import numpy as np


class FloorExchangeTests(unittest.TestCase):
    def test_floor_and_resident_have_separate_matrix_layouts(self):
        from phymeo_rendering.backends.instanced_floor import FloorDeviceMatrices
        from phymeo_rendering.backends._native_shared_matrices import SharedMatrices

        self.assertEqual((FloorDeviceMatrices.record_words, FloorDeviceMatrices.record_shapes),
                         (16, ((16,), (4, 4))))
        self.assertEqual((SharedMatrices.record_words, SharedMatrices.record_shapes),
                         (32, ((32,), (2, 4, 4))))

    @unittest.skipUnless(os.environ.get('PHYMEO_TEST_FLOOR_SHADER_ABI') == '1',
                         'requires a built shader package and a Vulkan graphics device')
    def test_legacy_and_reversed_depth_choose_opposite_surfaces(self):
        from phymeo_rendering.backends.instanced_floor import load_floor_library
        from phymeo_rendering.backends.instanced_floor_device import resolve_floor_runtime, select_discrete_device

        gpu = select_discrete_device()
        dll, shaders = resolve_floor_runtime()
        lib = load_floor_library(dll)
        # The geometry and projection are the same. Near=0 and near=1 must
        # pick different colours at the central pixel under their respective APIs.
        vertices = np.array([[-.55,-.55,0.,0.,0.,1.], [.55,-.55,0.,0.,0.,1.],
                             [0.,.55,0.,0.,0.,1.]], dtype=np.float32)
        indices = np.arange(3, dtype=np.uint32)
        mesh = np.array([[0,3,0,3]], dtype=np.uint32)
        draws = np.array([[0,2]], dtype=np.uint32)
        kinds = np.zeros(2, dtype=np.uint32)
        colors = np.array([[1,0,0,1],[0,0,1,1]], dtype=np.float32)
        matrices = np.tile(np.eye(4, dtype=np.float32), (2,1,1))
        matrices[:,3,2] = (.25, .75)
        vp = np.eye(4, dtype=np.float32)
        vp[2,3] = .1
        image = np.empty((64,64,4), dtype=np.uint8)
        with patch.dict(os.environ, PHYMEO_FLOOR_SHADER_DIR=str(shaders)):
            for create, reverse in ((lib.floor_create, False), (lib.floor_create_visible, True)):
                owner = create(gpu.index, 64, 64)
                self.assertTrue(owner, lib.floor_error())
                try:
                    self.assertIs(json.loads(lib.floor_info(owner))['reverse_camera_depth'], reverse)
                    self.assertEqual(lib.floor_upload(owner, vertices.ctypes.data, 3, indices.ctypes.data, 3,
                                                      mesh.ctypes.data, 1, draws.ctypes.data, kinds.ctypes.data,
                                                      colors.ctypes.data, 2), 0, lib.floor_error())
                    self.assertEqual(lib.floor_render(owner, matrices.ctypes.data, vp.ctypes.data,
                                                      image.ctypes.data), 0, lib.floor_error())
                    self.assertEqual(int(image[32,32,:3].argmax()), 2 if reverse else 0)
                finally:
                    lib.floor_destroy(owner)

    @unittest.skipUnless(os.environ.get('PHYMEO_TEST_SHARED_FLOOR') == '1',
                         'set PHYMEO_TEST_SHARED_FLOOR=1 for a CUDA/Vulkan device test')
    def test_two_cuda_pose_generations_match_independent_host_raster(self):
        import torch
        from phymeo_rendering.backends.instanced_floor import FloorDeviceMatrices, create_shared_floor
        from phymeo_rendering.backends.instanced_floor import load_floor_library
        from phymeo_rendering.backends._native_shared_matrices import cuda_identity
        from phymeo_rendering.backends.instanced_floor_device import resolve_floor_runtime, select_discrete_device

        ordinal = int(os.environ.get('PHYMEO_TEST_SHARED_CUDA_INDEX', '0'))
        gpu = select_discrete_device(device_uuid=cuda_identity(ordinal)[2].hex())
        dll, shaders = resolve_floor_runtime(shared=True)
        lib = load_floor_library(dll)
        size = 96
        with patch.dict(os.environ, PHYMEO_FLOOR_SHADER_DIR=str(shaders)):
            host = lib.floor_create_visible(gpu.index, size, size)
            self.assertTrue(host, lib.floor_error())
            self.addCleanup(lib.floor_destroy, host)
            shared = create_shared_floor(lib, gpu.index, size, size, None, ordinal)
        exchange = None
        try:
            vertices = np.array([[-.35,-.35,.5,0,0,1],[.35,-.35,.5,0,0,1],
                                 [0,.35,.5,0,0,1]], dtype=np.float32)
            vertices = np.tile(vertices, (2, 1))
            indices = np.array([0,1,2,0,1,2], np.uint32)
            ranges = np.array([[0,3,0,3],[3,3,3,3]], np.uint32)
            groups, mesh = np.array([[0,1],[1,1]], np.uint32), np.array([0,1], np.uint32)
            color = np.array([[1,0,0,1],[0,0,1,1]], np.float32)
            for owner in (host, shared):
                self.assertEqual(lib.floor_upload(owner,vertices.ctypes.data,6,indices.ctypes.data,6,
                                                  ranges.ctypes.data,2,groups.ctypes.data,mesh.ctypes.data,
                                                  color.ctypes.data,2), 0, lib.floor_error())
            self.assertEqual(json.loads(lib.floor_info(shared))['matrix_source'], 'vertex-shader-std430-ssbo')
            self.assertEqual(json.loads(lib.floor_info(host))['matrix_source'], 'vertex-attribute')
            exchange = FloorDeviceMatrices(lib, shared, 2, cuda_device=ordinal)
            exchange.open()
            stream = torch.cuda.Stream(device=ordinal)
            counts = np.array([[1, 1], [1, 1]], np.uint32)
            vp = np.eye(4, dtype=np.float32)
            vp[2, 3] = .1  # visible positive depth plus finite shader camera direction
            ref = np.empty((size, size, 4), np.uint8)
            image = np.empty_like(ref)
            previous = None
            for x in (-.35, .35):
                matrix = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
                matrix[:, 3, 0] = (x, -x)
                self.assertEqual(lib.floor_render_visible(host, matrix.ctypes.data, vp.ctypes.data,
                                                         counts.ctypes.data, 2, ref.ctypes.data),
                                 0, lib.floor_error())
                with torch.cuda.stream(stream):
                    packed = torch.from_numpy(matrix).to(device=torch.device('cuda', ordinal))
                with exchange.publish(packed, producer_stream=stream) as token:
                    exchange.draw(token, vp, counts, rgba=image)
                    np.testing.assert_array_equal(image, ref)
                with self.assertRaisesRegex(ValueError, 'active matrix publication'):
                    exchange.draw(token, vp, counts, rgba=image)
                if previous is not None:
                    self.assertGreater(np.count_nonzero(np.any(previous != image, axis=-1)), 50)
                previous = image.copy()
            diag = exchange.diagnostics()
            self.assertEqual((diag['publications'], diag['captures'], diag['matrix_d2d_bytes']), (2, 2, 256))
        finally:
            if exchange is not None:
                exchange.close()
            lib.floor_destroy(shared)
