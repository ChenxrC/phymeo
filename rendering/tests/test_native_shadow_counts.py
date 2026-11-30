"""CPU/source contracts for word10 only; actual device gates are separate."""
from pathlib import Path
import math
from tempfile import TemporaryDirectory
import re
import unittest

import test_native_shadow_counts_device as device_tests
from test_native_shadow_counts_device import direct_shadow_wrapper, overflow_wrapper
from phymeo_rendering.assets import DielectricMaterial

SHADERS = Path(__file__).parents[1] / 'src/phymeo_rendering/backends/_shaders'
U = 0xffffffff


def grouped_uint_model(initial, groups):
    total, flags = initial, 0
    for group in groups:
        local = 0
        for amount in group:
            if local > U - amount:flags |= 32
            local = (local + amount) & U
        if total > U - local:flags |= 32
        total = (total + local) & U
    return total, flags


def body(source, name):
    start = source.index('{', source.index('void ' + name + '('))
    depth = 1
    for index in range(start + 1, len(source)):
        depth += (source[index] == '{') - (source[index] == '}')
        if depth == 0:return source[start + 1:index]
    raise AssertionError('unterminated function')


class NativeShadowCountHost(unittest.TestCase):
    def test_actual_device_fixtures_construct_all_branches_without_a_native_device(self):
        # Exercise the real CPU fixture path, including each dataclass validator.
        # Calling fixture directly neither runs GPU setUp nor loads a native DLL.
        device_case = device_tests.NativeShadowCountsDevice('test_custom_direct_shadow_main_keeps_global_word10')
        with TemporaryDirectory(prefix='phymeo-shadow-fixture-') as directory:
            for name, options in (('legacy', {}), ('rough', {'rough': True}),
                                  ('inert', {'inert': True, 'width': 1, 'height': 1})):
                with self.subTest(branch=name):
                    device_case.root = Path(directory) / name
                    device_case.root.mkdir()
                    scene, frame, camera = device_case.fixture(**options)
                    self.assertEqual(frame.key.scene_key, scene.key)
                    self.assertEqual(camera.frame_key, frame.key)
                    for mesh in scene.meshes:self.assertTrue(Path(mesh.uri).is_file())
                    dielectrics = [m for m in scene.materials if isinstance(m, DielectricMaterial)]
                    if name == 'inert':
                        self.assertFalse(dielectrics)
                        self.assertEqual((camera.width, camera.height, camera.fx_px, camera.fy_px), (1, 1, 1., 1.))
                    else:
                        self.assertEqual([m.roughness for m in dielectrics], [.3 if name == 'rough' else 0.])
                        self.assertEqual(len(scene.lights), 1)
                        self.assertAlmostEqual(math.fsum(x*x for x in scene.lights[0].direction), 1., places=15)
                        self.assertLess(scene.lights[0].direction[2], 0.)

    def test_grouped_positive_integer_statistics_are_exact_not_estimates(self):
        for initial, groups in [(0, [[1] * 100, [1] * 30]), (17, [[], [0, 2, 3], [1, 9]]),
                                (1, [[1000000000], [1000000000, 1000000000]])]:
            total = initial + sum(map(sum, groups))
            self.assertEqual(grouped_uint_model(initial, groups), (total, 0))

    def test_local_wrap_remains_fatal_even_when_flushed_amount_is_zero(self):
        self.assertEqual(grouped_uint_model(17, [[U, 1]]), (17, 32))

    def test_global_flush_overflow_remains_fatal32(self):
        self.assertEqual(grouped_uint_model(U - 2, [[1, 1, 1]]), (0, 32))

    def test_only_word10_is_private_and_custom_scope_defaults_global(self):
        source = (SHADERS / 'resident_dielectric.glsl').read_text(encoding='utf-8')
        self.assertIn('bool dielectricLocalShadowQueriesActive=false;', source)
        count = body(source, 'dielectricCount')
        self.assertIn('if(index==10u&&dielectricLocalShadowQueriesActive)', count)
        self.assertIn('atomicAdd(dielectricStatus.words[index],amount)', count)
        flush = body(source, 'dielectricFlushShadowQueries')
        self.assertIn('atomicAdd(dielectricStatus.words[10],amount)', flush)
        self.assertIn('dielectricLocalShadowQueriesActive=false;', flush)
        self.assertIn('old>0xffffffffu-amount', count)
        self.assertIn('old>0xffffffffu-amount', flush)
        self.assertNotIn('dielectricLocalShadowQueries', source[source.index('void dielectricFail('):])

    def test_both_main_alternatives_flush_after_transport_and_before_return(self):
        source = (SHADERS / 'resident.frag').read_text(encoding='utf-8')
        self.assertEqual(source.count('void main()'), 2)
        self.assertEqual(source.count('dielectricBeginShadowQueries();'), 2)
        self.assertEqual(source.count('dielectricFlushShadowQueries();'), 2)
        self.assertIn('residentDielectricCameraRadiance();dielectricFlushShadowQueries();', source)
        self.assertIn('dielectricFlushShadowQueries();\n    return;', source)
        transport = (SHADERS / 'resident_dielectric_transport.glsl').read_text(encoding='utf-8')
        self.assertNotIn('dielectricBeginShadowQueries', transport)  # no sample/replay reset

    def test_fatal_and_precision_claims_remain_immediate_global(self):
        dielectric = (SHADERS / 'resident_dielectric.glsl').read_text(encoding='utf-8')
        self.assertIn('atomicOr(dielectricStatus.words[0],flag)', body(dielectric, 'dielectricFail'))
        main = (SHADERS / 'resident_dielectric_main_precision.glsl').read_text(encoding='utf-8')
        shadow = (SHADERS / 'resident_dielectric_shadow_precision.glsl').read_text(encoding='utf-8')
        self.assertIn('atomicAdd(dielectricStatus.words[18],1u)', shadow)
        self.assertIn('atomicAdd(dielectricStatus.words[24],1u)', main)
        self.assertIn('atomicAdd(dielectricStatus.words[25],1u)', main)
        self.assertIn('request>=DSP_RAYS', shadow)
        self.assertIn('request>=DMP_REQUESTS', main)
        self.assertIn('query>=DMP_QUERIES||ray.queries>=33u', main)

    def test_status_words_are_not_loaded_as_optical_decisions(self):
        # There is one binding17 declaration; every direct word access in
        # production source is an atomic (including returned budget claims).
        aliases = 0
        for path in SHADERS.iterdir():
            if path.suffix not in ('.glsl', '.frag', '.comp'):continue
            source = re.sub(r'/\*.*?\*/|//[^\n]*', '', path.read_text(encoding='utf-8'), flags=re.S)
            aliases += len(re.findall(r'binding\s*=\s*17\b', source))
            for use in re.finditer(r'dielectricStatus\.words\[[^\]]+\]', source):
                self.assertRegex(source[max(0, use.start() - 32):use.start()], r'atomic(?:Add|Or|Max)\(\s*$', str(path))
        self.assertEqual(aliases, 1)

    def test_device_negative_wrappers_use_production_helpers_and_runtime_inputs(self):
        source = (SHADERS / 'resident.frag').read_text(encoding='utf-8')
        for mode in ('local', 'global'):
            wrapper = overflow_wrapper(source, mode).rsplit('void main()', 1)[1]
            self.assertIn('productionMain();', wrapper)
            self.assertIn('~uint(abs(u.camera.x))', wrapper)
            self.assertIn('uint(u.intrinsics.x)', wrapper)
            self.assertIn('u.options.w==1.0', wrapper)
            self.assertIn('dielectricFlushShadowQueries();', wrapper)
            self.assertNotIn('dielectricFail(', wrapper)
            self.assertNotIn('atomic', wrapper)
        direct = direct_shadow_wrapper(source).rsplit('void main()', 1)[1]
        self.assertIn('residentDielectricShadow(', direct)
        self.assertNotIn('dielectricBeginShadowQueries', direct)
        self.assertNotIn('dielectricFlushShadowQueries', direct)


if __name__ == '__main__':unittest.main()
