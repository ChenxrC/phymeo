"""Opaque transport contracts. PHYMEO_NATIVE_TRANSPORT_DLL enables real Vulkan checks."""
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from phymeo_rendering.assets import CoatedMaterial
from phymeo_rendering.backends import UnsupportedRequestError
from phymeo_rendering.backends._native_device import NativeDevice
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.outputs import Channel
from phymeo_rendering.studio import StudioLighting
import test_native_indirect_device as fixture


MODES = {'ambient_occlusion': ('contact', 0), 'occluded_bounce': ('transport', 2)}
OPTIONS = dict(resident=True, texture_filtering='footprint', shadow_mode='ray_query')


class TransportContract(unittest.TestCase):
    def test_requires_opaque_footprint_ray_queries_and_independent_history(self):
        for mode in MODES:
            for extra in (dict(texture_filtering='legacy'), dict(shadow_mode='software'),
                          dict(resident=False), dict(progressive=True), dict(linear_output=True),
                          dict(indirect_bounces=2), dict(dielectric_mode='smooth', linear_output=True)):
                with self.subTest(mode=mode, options=extra):
                    with self.assertRaises(UnsupportedRequestError):
                        NativeBackend(indirect_mode=mode, **(OPTIONS | extra))

    def test_opaque_material_prefilter_and_explicit_incompatible_modes(self):
        self.assertEqual(NativeBackend().texture_prefilter_sigma, 0.)
        for bad in (-1., 4.01, float('nan'), float('inf'), True, '1'):
            with self.assertRaises(ValueError):
                NativeBackend(texture_prefilter_sigma=bad, **OPTIONS)
        for extra in (dict(texture_filtering='legacy'), dict(dielectric_mode='smooth', linear_output=True)):
            with self.assertRaises(UnsupportedRequestError):
                NativeBackend(texture_prefilter_sigma=.7, **(OPTIONS | extra))

    def test_selects_distinct_programs_without_changing_vertex_or_sensor_layout(self):
        with TemporaryDirectory() as folder, patch.object(NativeDevice, '__init__', return_value=None):
            scene = fixture.IndirectDevice().fixture(Path(folder))
            for mode, (suffix, _) in MODES.items():
                for reflection in ('environment', 'rough_specular'):
                    renderer = NativeBackend(indirect_mode=mode, reflection_mode=reflection,
                                             texture_prefilter_sigma=.7, area_light_grid=4, **OPTIONS)
                    device = renderer._scene_device(scene)
                    base = 'resident_rayquery_footprint'
                    if reflection == 'rough_specular':
                        base += '_reflection'
                    self.assertEqual(device._shader_filename('frag'), f'{base}_indirect_{suffix}_area4.frag.spv')
                    self.assertEqual(device._shader_filename('vert'), 'resident_rayquery.vert.spv')


@unittest.skipUnless(os.getenv('PHYMEO_NATIVE_TRANSPORT_DLL'), 'explicit opaque transport GPU slot')
class TransportDevice(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.helper = fixture.IndirectDevice()
        self.scene = self.helper.fixture(Path(temporary.name))
        self.sky = StudioLighting(environment_radiance=.2, panel_strength=0.)

    def shot(self, scene, mode, *, blocked=False, **options):
        dll = Path(os.environ['PHYMEO_NATIVE_TRANSPORT_DLL'])
        owner = NativeBackend(library_path=dll, shader_directory=dll.parent,
                              device_index=int(os.getenv('PHYMEO_NATIVE_DEVICE_INDEX', '1')),
                              validation=os.getenv('PHYMEO_NATIVE_VALIDATION') == '1',
                              indirect_mode=mode, indirect_seed=47, **OPTIONS, **options).open_scene(scene)
        try:
            pose = self.helper.frame(block=.3 if blocked else 10.)
            image = self.helper.shot(owner, *pose)
            self.assertEqual(self.helper.shot(owner, *pose), image)
            if mode in MODES:
                info = owner.diagnostics()['device']['resident_indirect_info']
                self.assertEqual((info['enabled'], info['seed'], info['samples_per_pixel'], info['max_bounces']),
                                 (1, 47, 16, MODES[mode][1]))
            return image
        finally:
            self.helper.close(owner)

    def assert_sensors_match(self, expected, actual):
        for channel in fixture.SENSORS:
            self.assertEqual(expected[channel], actual[channel], channel)

    def test_open_uniform_environment_is_neither_doubled_nor_attenuated(self):
        scene = replace(self.scene, instances=self.scene.instances[:1], lights=())
        baseline = self.shot(scene, 'none', studio=self.sky)
        self.assertGreater(self.helper.roi_mean(baseline), 30.)
        for mode in MODES:
            actual = self.shot(scene, mode, studio=self.sky)
            self.assert_sensors_match(baseline, actual)
            self.assertLessEqual(max(abs(baseline[Channel.RGB][i + c] - actual[Channel.RGB][i + c])
                                     for i in fixture.ROI for c in range(3)), 1)

    def test_occlusion_strengthens_near_wall_and_leaves_direct_light_alone(self):
        corner = replace(self.scene, lights=())
        baseline = self.shot(corner, 'none', studio=self.sky)
        occluded = self.shot(corner, 'ambient_occlusion', studio=self.sky)
        self.assert_sensors_match(baseline, occluded)

        def loss(xs):
            # Top camera projects the x=.6 wall foot at column 50.
            pixels = [3 * (64 * y + x) for y in range(20, 44) for x in xs]
            return sum(baseline[Channel.RGB][i] - occluded[Channel.RGB][i] for i in pixels) / len(pixels)

        self.assertGreater(loss(range(43, 49)), loss(range(8, 14)) + 5.)
        # No environment: an explicit light already has its own visibility.
        panels = StudioLighting(environment_radiance=0., panel_strength=1.)
        direct = self.shot(corner, 'none', studio=panels)
        self.assertGreater(self.helper.roi_mean(direct), 0.)
        self.assertEqual(self.shot(corner, 'ambient_occlusion', studio=panels), direct)

    def test_red_wall_returns_radiance_and_interposed_wall_blocks_it(self):
        # Grazing directional light illuminates only the red wall, never the floor.
        ao = self.shot(self.scene, 'ambient_occlusion')
        colored = self.shot(self.scene, 'occluded_bounce')
        blocked = self.shot(self.scene, 'occluded_bounce', blocked=True)
        self.assert_sensors_match(ao, colored)
        mean = self.helper.roi_mean
        self.assertEqual(mean(ao), 0.)
        self.assertGreater(mean(colored), 25.)
        self.assertGreater(mean(colored), 4 * mean(colored, 1))
        self.assertLess(mean(blocked), .1 * mean(colored))

    def test_coated_metal_rough_reflections_preserve_sensors_and_reject_diffuse(self):
        metal = CoatedMaterial('white', (.6,) * 3, 1., .38, coat_weight=.25, coat_roughness=.08)
        scene = replace(self.scene, materials=(metal, *self.scene.materials[1:]), lights=())
        options = dict(studio=self.sky, msaa_samples=4, area_light_grid=4,
                       reflection_mode='rough_specular', rough_reflection_samples=4)
        original = self.shot(scene, 'none', **options)
        ao = self.shot(scene, 'ambient_occlusion', **options)
        result = self.shot(scene, 'occluded_bounce', **options)
        self.assert_sensors_match(original, ao)
        self.assert_sensors_match(original, result)
        # Only the diffuse lobe participates in AO, so metal must stay identical.
        self.assertEqual([original[Channel.RGB][p:p+3] for p in fixture.ROI],
                         [ao[Channel.RGB][p:p+3] for p in fixture.ROI])
        self.assertGreater(self.helper.roi_mean(result), 0.)
