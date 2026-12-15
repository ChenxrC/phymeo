"""Real Vulkan tests. Set PHYMEO_NATIVE_OPAQUE_DLL to a compiled shader bundle."""
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from phymeo_rendering.assets import TextureMap, TexturedMaterial
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest, RenderPath
from phymeo_rendering.scene import DirectionalLight
import test_native_normal_device as normal_fixture


@unittest.skipUnless(os.getenv('PHYMEO_NATIVE_OPAQUE_DLL'), 'explicit resident opaque GPU slot')
class OpaqueMipDevice(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.scene, self.frame, self.camera = normal_fixture.NativeNormalDevice.inputs(self.root)

    def stripes(self, name, first, second):
        from PIL import Image
        path = self.root / (name + '.png')
        Image.frombytes('RGB', (128, 128), bytes(first + second) * (128 * 64)).save(path)
        return TextureMap(str(path), sha256(path.read_bytes()).hexdigest())

    def capture(self, mat, mode, samples=4, shadow='software'):
        import numpy as np
        dll = Path(os.environ['PHYMEO_NATIVE_OPAQUE_DLL'])
        renderer = NativeBackend(library_path=dll, shader_directory=dll.parent,
            device_index=int(os.getenv('PHYMEO_NATIVE_DEVICE_INDEX', '1')),
            validation=os.getenv('PHYMEO_NATIVE_VALIDATION') == '1',
            resident=True, shadow_mode=shadow, msaa_samples=samples,
            texture_filtering=mode, texture_max_anisotropy=8)
        scene = replace(self.scene, materials=(mat,))
        request = CaptureRequest(self.camera, RenderPath.RASTER, tuple(Channel))
        with closing(renderer.open_scene(scene)) as session:
            capture = session.capture(self.frame, request)
            planes = {p.channel: p.data for p in capture.planes}
            if mode == 'footprint':
                info = session.diagnostics()['device']['resident_filtering_info']
                self.assertEqual((info['filtering_abi_version'], info['enabled']), (1, 1))
                self.assertEqual(info['max_anisotropy'], 8)
            rgb = np.frombuffer(planes.pop(Channel.RGB), np.uint8).reshape(25, 33, 3)
        return rgb, planes

    def test_minified_stripes_and_sensor_invariance(self):
        texture = self.stripes('color', (0, 0, 0), (255, 255, 255))
        surface = TexturedMaterial('surface', (.65,) * 3, 0., 1., texture)
        for samples in (1, 4):
            with self.subTest(samples=samples):
                old, sensors = self.capture(surface, 'legacy', samples)
                new, filtered = self.capture(surface, 'footprint', samples)
                self.assertEqual(filtered, sensors)
                old_roi, new_roi = (rgb[6:19, 9:24, 0] for rgb in (old, new))
                self.assertGreater(old_roi.std(), 5.)
                self.assertLess(new_roi.std(), .2 * old_roi.std())
                self.assertGreater(new_roi.mean(), 20.)

    def test_unresolved_normal_variance_broadens_an_aligned_highlight(self):
        # Opposite slopes cancel in the mean direction. Without variance
        # compensation they would retain the peak of a flat polished surface.
        self.scene = replace(self.scene, lights=(DirectionalLight((0., 0., -1.), (.25,) * 3),))
        flat = self.stripes('flat', (128, 128, 255), (128, 128, 255))
        corrugated = self.stripes('normal', (204, 128, 230), (51, 128, 230))
        material = TexturedMaterial('surface', (.2,) * 3, 1., .28, normal_map=flat)
        for shadow in ('software', 'ray_query'):
            with self.subTest(shadow=shadow):
                a, sensors = self.capture(material, 'footprint', shadow=shadow)
                b, filtered = self.capture(replace(material, normal_map=corrugated),
                                           'footprint', shadow=shadow)
                self.assertEqual(filtered, sensors)
                self.assertGreater(int(a[12, 16, 0]), int(b[12, 16, 0]) + 10)
                self.assertGreater(int(b[12, 16, 0]), 0)
