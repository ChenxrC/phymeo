"""Opt-in small GPU word10 equivalence and real unsigned-overflow gates.

These tests do not replace the later full-size C5/C6 four-array comparison.
Default CPU discovery neither compiles GLSL nor opens a GPU/native library.
"""
import ctypes as ct
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import unittest

import test_native_microfacet_device as helpers
from phymeo_rendering.assets import DielectricMaterial, Material
from phymeo_rendering.backends import UnsupportedRequestError
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.backends._native_device import _Counts
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest, RenderPath
from phymeo_rendering.scene import DirectionalLight, Instance, VisualScene
from phymeo_rendering.studio import StudioLighting


def overflow_wrapper(source, kind):
    if kind not in ('local', 'global') or source.count('void main()') != 2:
        raise ValueError('expected local/global mode and two production main alternatives')
    operations = ('dielectricBeginShadowQueries();dielectricCount(10u,large);dielectricCount(10u,one);dielectricFlushShadowQueries();'
                  if kind == 'local' else
                  'dielectricCount(10u,large);dielectricBeginShadowQueries();dielectricCount(10u,one);dielectricFlushShadowQueries();')
    return source.replace('void main()', 'void productionMain()') + '''
// Test only. Two independent runtime UBO fields supply UINT_MAX and1; no
// constant overflow/fatal injection and no replacement arithmetic helper.
void main(){
    productionMain();
    uint large=~uint(abs(u.camera.x));uint one=uint(u.intrinsics.x);
    if(u.options.w==0.0)rgb=vec4(float(large&65535u),float(large>>16u),float(one),1.0);
    if(u.options.w==1.0){''' + operations + '''}
}
'''


def direct_shadow_wrapper(source):
    if source.count('void main()') != 2:
        raise ValueError('two production main alternatives required')
    return source.replace('void main()', 'void productionMain()') + '''
// A custom main deliberately does NOT Begin/Flush. The original immediate
// global word10 path must remain usable by existing precision/math probes.
void main(){
    if(u.options.w < -1.0){productionMain();return;}
    vec3 value=residentDielectricShadow(vec3(100.0),vec3(1,0,0),1.0);
    rgb=vec4(value,1.0);forwardDepth=0.0;instanceId=0u;valid=0u;
}
'''


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@unittest.skipUnless(os.environ.get('PHYMEO_NATIVE_SHADOW_COUNTS_DLL'), 'explicit shadow-count GPU slot')
class NativeShadowCountsDevice(unittest.TestCase):
    def setUp(self):
        output = os.environ.get('PHYMEO_NATIVE_SHADOW_COUNTS_OUTPUT')
        self.assertTrue(output, 'retain explicit unique shadow-count evidence directory')
        short = {'test_legacy_raster_bytes_and_counters_match_c5': 'legacy',
                 'test_fullscreen_four_arrays_and_counters_match_c5': 'pair',
                 'test_custom_direct_shadow_main_keeps_global_word10': 'direct',
                 'test_local_overflow32_rejects_previous_histories': 'local',
                 'test_global_flush_overflow32_rejects_previous_histories': 'global'}
        self.root = Path(output) / short[self._testMethodName]
        self.root.mkdir(parents=True, exist_ok=False)
        self.library = Path(os.environ['PHYMEO_NATIVE_SHADOW_COUNTS_DLL'])
        self.owners = []
        self.records = []
        self.addCleanup(self.finish)

    def finish(self):
        errors = []
        for owner in reversed(self.owners):
            try:
                owner.close()
            except BaseException as error:
                errors.append(repr(error))
        closed = [o.diagnostics()['device'] for o in self.owners]
        global_counts = None
        if self.owners:
            library = ct.CDLL(str(self.library));library.pr_counts.argtypes = [ct.POINTER(_Counts)];library.pr_counts.restype = ct.c_int
            counts = _Counts();rc = library.pr_counts(ct.byref(counts))
            global_counts = dict(return_code=rc, counts={k: int(getattr(counts, k)) for k in ('live_contexts', 'live_frames', 'live_resources')})
            if rc or any(global_counts['counts'].values()):errors.append('actual final global resources nonzero')
        for device in closed:
            t = device['resident_telemetry']
            if device['validation_errors'] or device['validation_warnings']:errors.append('validation nonzero')
            if (t['allocation_count'] != t['free_count'] or t['device_local_bytes_current'] or t['host_visible_bytes_current']):errors.append('actual allocation closure unbalanced')
        (self.root / 'receipt.json').write_text(json.dumps(dict(test=self.id(), records=self.records,
            owners_after_cleanup=closed, final_global_counts=global_counts, audit_errors=errors,
            scope='small device gate; not full-size8batch acceptance or performance claim'), indent=2), encoding='utf-8')
        self.assertFalse(errors, errors)

    def fixture(self, *, inert=False, rough=False, width=17, height=13):
        if inert:
            board = helpers.fixture.quad(self.root, 'board', -4, 4, -3, 3, -2)
            scene = VisualScene('word10-inert', (board,), (Material('white', (.5,) * 3, 0., 1.),),
                                (Instance(7, board.id, 'white', 'board'),))
        else:
            scene = helpers.fixture.slab_scene(self.root)
            light_direction = tuple(value / math.sqrt(1.13) for value in (-.3, -.2, -1.))
            scene = replace(scene, lights=(DirectionalLight(light_direction, (3., 3., 3.)),))
            if rough:scene = replace(scene, materials=tuple(replace(m, roughness=.3) if isinstance(m, DielectricMaterial) else m for m in scene.materials))
        frame, camera = helpers.fixture.exposure(scene, width=width, height=height)
        if inert:camera = replace(camera, fx_px=1., fy_px=1.)
        return scene, frame, camera

    def open(self, scene, **extra):
        options = dict(library_path=self.library, shader_directory=self.library.parent,
            device_index=int(os.environ.get('PHYMEO_NATIVE_SHADOW_COUNTS_DEVICE_INDEX', '1')),
            resident=True, shadow_mode='ray_query', linear_output=True, dielectric_mode='ggx',
            dielectric_camera_samples=4, dielectric_samples=4, dielectric_max_events=8,
            dielectric_accumulation=True, dielectric_guides=True, dielectric_tile_size=0,
            validation=True, studio=StudioLighting(environment_radiance=.5, panel_strength=0.))
        options.update(extra)
        owner = NativeBackend(**options).open_scene(scene);self.owners.append(owner);return owner

    def shot(self, owner, frame, camera, channels=tuple(Channel)):
        return {p.channel: p.data for p in owner.capture(frame, CaptureRequest(camera, RenderPath.RASTER, channels)).planes}

    def same_counts(self, a, b):
        for key in ('resident_dielectric_info', 'resident_dielectric_shadow_precision_info',
                    'resident_dielectric_main_precision_info', 'resident_dielectric_microfacet_info'):
            self.assertEqual(a.get(key), b.get(key), key)
        self.assertGreater(a['resident_dielectric_info']['shadow_queries'], 0)

    def test_legacy_raster_bytes_and_counters_match_c5(self):
        baseline = os.environ.get('PHYMEO_NATIVE_SHADOW_COUNTS_BASELINE_SHADERS')
        self.assertTrue(baseline, 'explicit immutable C5 shaders required')
        scene, frame, camera = self.fixture()
        options = dict(dielectric_mode='smooth', dielectric_camera_samples=1,
                       dielectric_accumulation=False, dielectric_guides=False, dielectric_tile_size=None)
        a = self.open(scene, shader_directory=Path(baseline), **options);b = self.open(scene, **options)
        self.assertEqual(self.shot(a, frame, camera), self.shot(b, frame, camera))
        self.assertEqual(a.read_linear_frame()['data'], b.read_linear_frame()['data'])
        ad, bd = a.diagnostics()['device'], b.diagnostics()['device'];self.same_counts(ad, bd)
        self.records.append(dict(default_legacy_raster_equal=True, baseline=ad, candidate=bd))

    def test_fullscreen_four_arrays_and_counters_match_c5(self):
        baseline = os.environ.get('PHYMEO_NATIVE_SHADOW_COUNTS_BASELINE_SHADERS')
        self.assertTrue(baseline, 'explicit immutable C5 shaders required')
        scene, frame, camera = self.fixture(rough=True)
        a = self.open(scene, shader_directory=Path(baseline));b = self.open(scene)
        for batch in range(2):
            self.assertEqual(self.shot(a, frame, camera), self.shot(b, frame, camera))
            hashes = {}
            for name, read, keywords in [('raw', 'read_linear_batch', {}), ('mean', 'read_linear_mean', {}),
                                         ('raw_guides', 'read_denoising_guides', {'accumulated': False}),
                                         ('mean_guides', 'read_denoising_guides', {'accumulated': True})]:
                av, bv = getattr(a, read)(**keywords)['data'], getattr(b, read)(**keywords)['data']
                self.assertEqual(av, bv, name)
                (self.root / f'batch{batch}-{name}.bin').write_bytes(bv)
                hashes[name] = hashlib.sha256(bv).hexdigest()
            ad, bd = a.diagnostics()['device'], b.diagnostics()['device'];self.same_counts(ad, bd)
            self.records.append(dict(batch=batch, four_arrays_byte_equal=True, hashes=hashes, baseline=ad, candidate=bd))

    def compile_probe(self, wrapper):
        repo = Path(__file__).parents[2]
        source = Path(os.environ.get('PHYMEO_NATIVE_SHADOW_COUNTS_SOURCE', repo / 'rendering/src/phymeo_rendering/backends/_shaders'))
        compiler = Path(os.environ.get('PHYMEO_NATIVE_SHADOW_COUNTS_GLSLANG', repo / 'artifacts/rendering/g3-table/toolchain/glslang-16.6.0-windows-x86_64-release/bin/glslang.exe'))
        self.assertTrue(compiler.is_file(), 'explicit compiler required, no conditional skip')
        before = {p.name: sha(p) for p in source.iterdir() if p.is_file()}
        bundle = self.root / 'probe';bundle.mkdir()
        # Only the four actually consumed unmodified programs are copied; the
        # camera fragment is newly compiled, never a hardlink to immutable data.
        for name in ('resident_rayquery.vert.spv', 'resident_rayquery_dielectric_ggx.frag.spv', 'resident_sky.vert.spv', 'resident_linear.comp.spv'):
            shutil.copyfile(self.library.parent / name, bundle / name)
        fragment = self.root / 'probe.frag';fragment.write_text(wrapper((source / 'resident.frag').read_text(encoding='utf-8')), encoding='utf-8')
        output = bundle / 'resident_rayquery_dielectric_ggx_camera.frag.spv'
        command = [str(compiler), '-V', '--target-env', 'vulkan1.2', '--glsl-version', '460',
            '-DPR_RESIDENT_RAY_QUERY=1', '-DPR_RESIDENT_LINEAR=1', '-DPR_RESIDENT_DIELECTRIC=1', '-DPR_RESIDENT_GGX=1',
            '-DPR_DIELECTRIC_CAMERA_PASS=1', '-I' + str(source), str(fragment), '-o', str(output)]
        compiled = subprocess.run(command, capture_output=True, text=True)
        (self.root / 'compile.log').write_text(compiled.stdout + compiled.stderr, encoding='utf-8')
        self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
        self.assertEqual(before, {p.name: sha(p) for p in source.iterdir() if p.is_file()})
        self.records.append(dict(instrumentation=True, command=command, compiler_sha256=sha(compiler),
            source_sha256=before, wrapper_sha256=sha(fragment), compiled_fragment_sha256=sha(output),
            library_sha256=sha(self.library)))
        return bundle

    def test_custom_direct_shadow_main_keeps_global_word10(self):
        bundle = self.compile_probe(direct_shadow_wrapper)
        scene, frame, camera = self.fixture(inert=True, width=1, height=1)
        owner = self.open(scene, shader_directory=bundle, dielectric_camera_samples=1, dielectric_samples=1, dielectric_guides=False)
        self.shot(owner, frame, camera, channels=(Channel.RGB,))
        self.assertEqual(struct.unpack('<4f', owner.read_linear_batch()['data']), (1., 1., 1., 1.))
        d = owner.diagnostics()['device'];self.assertEqual(d['resident_dielectric_info']['shadow_queries'], 1)
        self.assertEqual(d['resident_dielectric_info']['fatal_flags'], 0)
        self.records.append(dict(custom_main_did_not_begin_or_flush=True, actual_shadow_queries=1, device=d))

    def overflow(self, kind):
        bundle = self.compile_probe(lambda source: overflow_wrapper(source, kind))
        scene, frame, camera = self.fixture(inert=True, width=1, height=1)
        owner = self.open(scene, shader_directory=bundle, dielectric_camera_samples=1, dielectric_samples=1)
        self.shot(owner, frame, camera, channels=(Channel.RGB,))
        # Exact16-bit integer lanes echo the two dynamic runtime inputs.
        self.assertEqual(struct.unpack('<4f', owner.read_linear_batch()['data']), (65535., 65535., 1., 1.))
        self.assertEqual(owner.read_linear_mean()['batches'], 1)
        self.assertTrue(owner.read_denoising_guides()['data'])
        first = owner.diagnostics()['device'];self.assertEqual(first['resident_dielectric_info']['shadow_queries'], 0)
        with self.assertRaises(RuntimeError):self.shot(owner, frame, camera, channels=(Channel.RGB,))
        failed = owner.diagnostics()['device'];status = failed['resident_dielectric_info']
        self.assertEqual(status['fatal_flags'], 32);self.assertTrue(status['counter_overflow']);self.assertFalse(status['counters_valid'])
        self.assertEqual(failed['resident_dielectric_guides_info']['valid'], 0)
        for method in ('read_linear_batch', 'read_linear_mean', 'read_denoising_guides'):
            with self.assertRaises(UnsupportedRequestError):getattr(owner, method)()
        self.records.append(dict(actual_overflow_kind=kind, runtime_inputs_echo=[65535, 65535, 1],
            first_valid=first, failed=failed, previous_raw_mean_guides_refused=True,
            scope='real GPU execution of unchanged production count/flush helpers; synthetic counter inputs, not an optical correctness oracle'))

    def test_local_overflow32_rejects_previous_histories(self):self.overflow('local')
    def test_global_flush_overflow32_rejects_previous_histories(self):self.overflow('global')


if __name__ == '__main__':
    unittest.main()
