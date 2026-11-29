"""Opt-in true GPU GGX transport, r0 parity, null guides and history gates.

Independent mathematical module probes are separate from these whole-render
functional tests. No B3A quality threshold is decided by this small fixture.
"""
from dataclasses import replace
import importlib.util
import ctypes as ct
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from phymeo_rendering.assets import DielectricMaterial
from phymeo_rendering.backends import UnsupportedRequestError,SessionClosedError
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest,RenderPath
from phymeo_rendering.studio import StudioLighting

spec=importlib.util.spec_from_file_location('rough_device_fixture',Path(__file__).parents[1]/'examples/_dielectric_scene.py')
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)


@unittest.skipUnless(os.environ.get('PHYMEO_NATIVE_GGX_DLL'),'explicit GGX GPU slot')
class NativeMicrofacetDevice(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np=np;self.temp=TemporaryDirectory(prefix='phymeo-ggx-');self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.owners=[];self.addCleanup(self.close_all)

    def close_all(self):
        for owner in reversed(self.owners):
            owner.close();info=owner.diagnostics()['device'];t=info['resident_telemetry']
            self.assertEqual(info['validation_errors'],0);self.assertEqual(info['validation_warnings'],0)
            self.assertEqual(t['allocation_count'],t['free_count']);self.assertEqual(t['device_local_bytes_current'],0)
            self.assertEqual(t['host_visible_bytes_current'],0)
        if self.owners:
            for key in ('live_contexts','live_frames','live_resources'):
                self.assertEqual(self.owners[-1].diagnostics()['device'][key],0)

    def open(self,scene,**extra):
        lib=Path(os.environ['PHYMEO_NATIVE_GGX_DLL'])
        config=dict(library_path=lib,shader_directory=lib.parent,
            device_index=int(os.environ.get('PHYMEO_NATIVE_GGX_DEVICE_INDEX','1')),
            resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='ggx',
            dielectric_camera_samples=4,dielectric_samples=8,dielectric_max_events=32,
            dielectric_accumulation=True,dielectric_guides=True,dielectric_smooth_normals=True,validation=True,
            studio=StudioLighting(environment_radiance=.7,panel_strength=0.))
        config.update(extra);owner=NativeBackend(**config).open_scene(scene);self.owners.append(owner);return owner

    def shot(self,owner,frame,camera,channels=tuple(Channel)):
        return {p.channel:p.data for p in owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,channels)).planes}

    def guide64(self,read):
        self.assertEqual(read['format'],'DIELECTRIC_GUIDES64F32_LE');self.assertEqual(read['guides_abi_version'],2)
        self.assertEqual((read['record_stride'],read['null_offset'],read['rough_events_offset']),(64,48,48))
        a=self.np.frombuffer(read['data'],'<f4').reshape(read['height'],read['width'],16).copy()
        self.assertTrue(self.np.isfinite(a).all());self.np.testing.assert_allclose(a[:,:,3]+a[:,:,8:13].sum(axis=-1),1,atol=2e-5,rtol=0)
        self.np.testing.assert_array_equal(a[:,:,13:],0)
        return a

    def test_exact_r0_rgb_sensors_and_legacy_guide_fields_match_smooth_mode(self):
        scene=fixture.slab_scene(self.root/'r0',attenuation_color=(.7,.8,.9),attenuation_distance=1.)
        frame,camera=fixture.exposure(scene,width=32,height=24)
        for normals in (False,True):
            with self.subTest(smooth_normals=normals):
                smooth=self.open(scene,dielectric_mode='smooth',dielectric_smooth_normals=normals)
                rough=self.open(scene,dielectric_smooth_normals=normals)
                a=self.shot(smooth,frame,camera);b=self.shot(rough,frame,camera)
                self.assertEqual(a,b)
                self.assertEqual(smooth.read_linear_batch()['data'],rough.read_linear_batch()['data'])
                old=smooth.read_denoising_guides(accumulated=False);new=rough.read_denoising_guides(accumulated=False)
                av=self.np.frombuffer(old['data'],'<f4').reshape(24,32,12);bv=self.guide64(new)
                self.np.testing.assert_array_equal(av,bv[:,:,:12]);self.np.testing.assert_array_equal(bv[:,:,12],0)
                info=rough.diagnostics()['device']['resident_dielectric_microfacet_info']
                self.assertEqual((info['rough_events'],info['null_events'],info['numerical_failure']),(0,0,0))

    def test_nonzero_roughness_samples_actual_rt_and_separate_null_guides(self):
        scene=fixture.slab_scene(self.root/'rough')
        scene=replace(scene,materials=tuple(replace(m,roughness=.7) if isinstance(m,DielectricMaterial) else m for m in scene.materials))
        frame,camera=fixture.exposure(scene,width=32,height=24);owner=self.open(scene)
        self.shot(owner,frame,camera)
        a=self.guide64(owner.read_denoising_guides(accumulated=False))
        info=owner.diagnostics()['device'];m=info['resident_dielectric_microfacet_info'];d=info['resident_dielectric_info']
        self.assertEqual((m['supported'],m['valid'],m['numerical_failure']),(1,1,0))
        self.assertGreater(m['rough_events'],0);self.assertGreater(m['null_events'],0)
        self.assertGreater(d['reflections'],0);self.assertGreater(d['transmissions'],0)
        self.assertGreater(float(a[:,:,12].sum()),0)
        raw=self.np.frombuffer(owner.read_linear_batch()['data'],'<f4');self.assertTrue(self.np.isfinite(raw).all())
        self.assertTrue((raw>=0).all())

    def test_matched_ior_rough_is_straight_delta_without_model_null(self):
        scene=fixture.slab_scene(self.root/'matched',ior=1.,attenuation_color=(.25,.5,.8),attenuation_distance=1.)
        rough_scene=replace(scene,materials=tuple(replace(m,roughness=.3) if isinstance(m,DielectricMaterial) else m for m in scene.materials))
        frame,camera=fixture.exposure(scene,width=24,height=18)
        a=self.open(scene,dielectric_mode='smooth');b=self.open(rough_scene)
        self.shot(a,frame,camera);self.shot(b,frame,camera)
        self.np.testing.assert_allclose(self.np.frombuffer(a.read_linear_batch()['data'],'<f4'),self.np.frombuffer(b.read_linear_batch()['data'],'<f4'),atol=2e-6,rtol=1e-6)
        g=self.guide64(b.read_denoising_guides(accumulated=False));self.np.testing.assert_array_equal(g[:,:,12],0)
        self.assertEqual(b.diagnostics()['device']['resident_dielectric_microfacet_info']['null_events'],0)

    def test_old_native_and_sampling1_prototype_reject_sampling2_shader_before_device(self):
        paths=(os.environ.get('PHYMEO_NATIVE_GGX_OLD_DLL'),os.environ.get('PHYMEO_NATIVE_GGX_PROTO1_DLL'))
        if not all(paths):self.skipTest('explicit immutable old and proto1 DLLs required')
        folder=Path(os.environ['PHYMEO_NATIVE_GGX_DLL']).parent;programs=[]
        for name in ('resident.vert.spv','resident_rayquery_dielectric_ggx.frag.spv'):
            raw=(folder/name).read_bytes();programs.append((ct.c_uint32*(len(raw)//4)).from_buffer_copy(raw))
        expected=('main precision requires status shader layout3 and marker88 together','GGX shader ABI6 requires microfacet marker90')
        for path,message in zip(paths,expected,strict=True):
            lib=ct.CDLL(str(path));create=lib.pr_resident_create_ray_query
            create.argtypes=[ct.c_uint32,ct.c_uint32,ct.POINTER(ct.c_uint32),ct.c_size_t,ct.POINTER(ct.c_uint32),ct.c_size_t];create.restype=ct.c_void_p
            lib.pr_error.restype=ct.c_char_p
            handle=create(1,1,programs[0],ct.sizeof(programs[0]),programs[1],ct.sizeof(programs[1]))
            self.assertIsNone(handle);self.assertEqual(lib.pr_error().decode(),message)
            counts=(ct.c_uint64*3)();lib.pr_counts.argtypes=[ct.POINTER(ct.c_uint64)]
            self.assertEqual(lib.pr_counts(counts),0);self.assertEqual(list(counts),[0,0,0])

    def test_mixed_r0_and_rough_scene_runs_with_global_smooth_normals_true(self):
        scene=fixture.nested_scene(self.root/'mixed',matched_ior=False)
        scene=replace(scene,materials=tuple(replace(m,roughness=.15) if isinstance(m,DielectricMaterial) and m.id=='air' else m for m in scene.materials))
        frame,camera=fixture.exposure(scene,width=24,height=18);owner=self.open(scene)
        self.shot(owner,frame,camera);self.guide64(owner.read_denoising_guides(accumulated=False))
        d=owner.diagnostics()['device'];m=d['resident_dielectric_microfacet_info'];old=d['resident_dielectric_info']
        self.assertEqual(d['resident_dielectric_camera_info']['smooth_normals'],1)
        self.assertGreater(m['rough_events'],0);self.assertGreater(old['boundary_events'],m['rough_events'])
        self.assertEqual(m['sampling_shader_abi_version'],2);self.assertIn('r0 only',m['optical_normal_scope'])

    def test_open_uniform_endpoints_reach_actual_last_fresnel_path_for_1_3_8_64(self):
        # Invert the bijective production hash to put the third rough draw at
        # min/max23 in the LAST Fresnel path. A hidden float stratum transform
        # would turn max23 into1 at F3/8/64 and make the real sampler fatal.
        mask=(1<<32)-1
        def unxor(value,shift):
            result=value
            for _ in range(6):result=value^(result>>shift)
            return result&mask
        def inverse(value):
            value=unxor(value^0x9e3779b9,16)
            value=(value*pow(0x846ca68b,-1,1<<32))&mask
            value=unxor(value,15)
            value=(value*pow(0x7feb352d,-1,1<<32))&mask
            return unxor(value,16)
        scene=fixture.slab_scene(self.root/'rng',ior=1.)
        wide=fixture.box(self.root/'rng','wide',(-10,-10,-1.5),(10,10,-1.))
        scene=replace(scene,meshes=tuple(replace(wide,id=m.id) if m.id=='slab' else m for m in scene.meshes),
                      materials=tuple(replace(m,roughness=.3) if isinstance(m,DielectricMaterial) else m for m in scene.materials))
        frame,camera=fixture.exposure(scene,width=1,height=1)
        for count in (1,3,8,64):
            for target in (0,mask):
                state=target
                for _ in range(3):state=inverse(state)
                base=inverse(state)^(((count-1)*0x9e3779b9)&mask)
                seed=inverse(base)
                owner=self.open(scene,dielectric_camera_samples=1,dielectric_samples=count,dielectric_seed=seed)
                self.shot(owner,frame,camera)
                info=owner.diagnostics()['device']['resident_dielectric_microfacet_info']
                self.assertEqual(info['rough_events'],2*count,(count,target,info))
                self.assertEqual(info['null_events'],0)
                owner.close()

    def test_guide64_mean_sensor_only_reset_and_close_follow_rgb_history(self):
        scene=fixture.slab_scene(self.root/'history')
        scene=replace(scene,materials=tuple(replace(m,roughness=.15) if isinstance(m,DielectricMaterial) else m for m in scene.materials))
        frame,camera=fixture.exposure(scene,width=16,height=12);owner=self.open(scene)
        self.shot(owner,frame,camera);first=self.guide64(owner.read_denoising_guides(accumulated=False))
        self.shot(owner,frame,camera);second=self.guide64(owner.read_denoising_guides(accumulated=False))
        mean=self.guide64(owner.read_denoising_guides(accumulated=True))
        self.np.testing.assert_allclose(mean,(first+second)*.5,atol=3e-6,rtol=0)
        before=owner.read_denoising_guides(accumulated=True)['data']
        self.shot(owner,frame,camera,(Channel.FORWARD_DEPTH,Channel.INSTANCE_ID))
        self.assertEqual(owner.read_denoising_guides(accumulated=True)['data'],before)
        owner.reset_accumulation()
        with self.assertRaises(UnsupportedRequestError):owner.read_denoising_guides()
        owner.close()
        with self.assertRaises(SessionClosedError):owner.read_denoising_guides()


if __name__=='__main__':unittest.main()
