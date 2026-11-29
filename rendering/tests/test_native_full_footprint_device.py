"""Tiny actual full-footprint options, resources and status5 gates."""
from dataclasses import replace
import hashlib,os,struct,unittest
from pathlib import Path
from unittest.mock import patch
import test_native_filtering_device as helper_module
from phymeo_rendering.assets import Material
from phymeo_rendering.environment import RadianceEnvironment
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest,RenderPath
from phymeo_rendering.studio import StudioLighting

@unittest.skipUnless(os.environ.get('PHYMEO_NATIVE_FULL_FOOTPRINT_DLL'),'explicit full footprint GPU slot')
class NativeFullFootprintDevice(unittest.TestCase):
    def fixture(self):
        helper=helper_module.NativeFootprintDevice(methodName='runTest');helper.setUp();self.addCleanup(helper.doCleanups)
        scene,frame,camera=helper.scene();scene=replace(scene,materials=(Material('paint',(.2,)*3,0.,.3),))
        return helper,scene,frame,replace(camera,fx_px=4.,fy_px=4.)

    def open(self,helper,scene,studio):
        lib=Path(os.environ['PHYMEO_NATIVE_FULL_FOOTPRINT_DLL'])
        with patch.dict(os.environ,{'PHYMEO_NATIVE_FOOTPRINT_DLL':str(lib)}):
            return helper.open(scene,library_path=lib,shader_directory=lib.parent,dielectric_camera_samples=1,dielectric_samples=1,
                texture_field_samples=64,texture_field_sampling='stratified',studio=studio)

    def test_untextured_constant_environment_preserves_explicit_K64_anisotropy(self):
        helper,scene,frame,camera=self.fixture();owner=self.open(helper,scene,StudioLighting(environment_radiance=.5,panel_strength=0))
        owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,(Channel.RGB,)))
        d=owner.diagnostics()['device'];f=d['resident_footprint_info'];p=d['resident_environment_footprint_info']
        self.assertEqual((f['field_samples'],f['max_anisotropy'],f['status_layout_abi']),(64,8,5))
        self.assertTrue(f['counters_valid']);self.assertEqual(p['loaded'],0)
        self.assertEqual(d['resident_filtering_info']['enabled'],0)
        self.assertEqual(owner.read_denoising_guides()['rgb_history_batches'],1)

    def environment(self,helper):
        raw=b'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 8\n'+bytes((128,128,128,129))*32
        path=helper.root/'constant.hdr';path.write_bytes(raw)
        return RadianceEnvironment(str(path),hashlib.sha256(raw).hexdigest(),face_size=32)

    def test_untextured_HDR_IBL_really_uses_K64_after_camera_configuration(self):
        helper,scene,frame,camera=self.fixture();env=self.environment(helper)
        owner=self.open(helper,scene,StudioLighting(environment_map=env,panel_strength=0))
        owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,(Channel.RGB,)))
        d=owner.diagnostics()['device'];f=d['resident_footprint_info'];p=d['resident_environment_footprint_info']
        self.assertEqual((p['loaded'],p['max_anisotropy']),(1,8))
        if p.get('panorama_abi_version')==1:self.assertEqual((p['width'],p['height'],p['mip_levels']),(8,4,4))
        else:self.assertEqual((p['side'],p['mip_levels']),(32,6))
        self.assertEqual(f['field_samples'],64);self.assertGreater(f['counts']['field_k64'],0)
        self.assertEqual(d['resident_filtering_info']['enabled'],0)
        self.assertEqual(owner.read_linear_mean()['batches'],1)

    def test_HDR_miss_uses_ordinary_mips_with_no_sensor_occupancy(self):
        import numpy as np
        helper,scene,frame,camera=self.fixture()
        # Original8x4 is resolved in the source panorama (multi-tap LOD0 is
        # valid). This gate specifically needs a nonzero MINOR mip footprint.
        raw=b'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 32 +X 64\n'+bytes((128,128,128,129))*(64*32)
        path=helper.root/'constant-minification.hdr';path.write_bytes(raw)
        env=RadianceEnvironment(str(path),hashlib.sha256(raw).hexdigest(),face_size=32)
        moved=replace(frame,nodes=(replace(frame.nodes[0],world_pose=replace(frame.nodes[0].world_pose,position_m=(0.,0.,4.))),))
        owner=self.open(helper,scene,StudioLighting(environment_map=env,panel_strength=0))
        result=owner.capture(moved,CaptureRequest(camera,RenderPath.RASTER,tuple(Channel)))
        d=owner.diagnostics()['device'];f=d['resident_footprint_info']
        self.assertGreater(f['counts']['environment_calls'],0);self.assertGreater(f['counts']['environment_taps'],0)
        self.assertGreater(f['max_environment_lod'],0.)
        image=np.frombuffer(owner.read_linear_mean()['data'],'<f4').reshape(camera.height,camera.width,4)
        np.testing.assert_allclose(image[...,:3],1.,rtol=0,atol=2e-5)
        planes={p.channel:p.data for p in result.planes}
        self.assertEqual(planes[Channel.VALID],bytes(camera.width*camera.height))
        self.assertEqual(planes[Channel.INSTANCE_ID],bytes(camera.width*camera.height*4))
        self.assertTrue(np.isinf(np.frombuffer(planes[Channel.FORWARD_DEPTH],'<f4')).all())


    def rough_fixture(self,ior=1.5,roughness=.7):
        import test_native_microfacet_device as module
        from phymeo_rendering.assets import DielectricMaterial
        helper=module.NativeMicrofacetDevice(methodName='runTest');helper.setUp();self.addCleanup(helper.doCleanups)
        scene=module.fixture.slab_scene(helper.root/'full-rough',ior=ior,attenuation_color=(.25,.5,.8),attenuation_distance=1.)
        changed=replace(scene,materials=tuple(replace(m,roughness=roughness) if isinstance(m,DielectricMaterial) else m for m in scene.materials))
        frame,camera=module.fixture.exposure(scene,width=24,height=18)
        return helper,scene,changed,frame,camera

    def open_rough(self,helper,scene,**kw):
        lib=Path(os.environ['PHYMEO_NATIVE_FULL_FOOTPRINT_DLL'])
        with patch.dict(os.environ,{'PHYMEO_NATIVE_GGX_DLL':str(lib),'PHYMEO_NATIVE_GGX_DEVICE_INDEX':os.environ.get('PHYMEO_NATIVE_FOOTPRINT_DEVICE_INDEX','1')}):
            return helper.open(scene,texture_filtering='footprint',texture_field_sampling='stratified',texture_field_samples=16,**kw)

    def test_rough_RT_null_and_real_same_uniform_JVP_are_active(self):
        helper,_,scene,frame,camera=self.rough_fixture()
        owner=self.open_rough(helper,scene);helper.shot(owner,frame,camera);helper.guide64(owner.read_denoising_guides())
        d=owner.diagnostics()['device'];f=d['resident_footprint_info'];o=d['resident_dielectric_info'];m=d['resident_dielectric_microfacet_info']
        self.assertEqual((f['status_layout_abi'],m['status_layout_abi']),(5,5))
        self.assertTrue(f['counters_valid']);self.assertIn('JVP',f['derivative_method'])
        self.assertGreater(f['counts']['rough_interfaces'],0);self.assertGreater(f['counts']['rough_jvp_evaluations'],0)
        self.assertGreater(f['counts']['rough_latent_evaluations'],0)
        self.assertGreater(f['counts']['rough_interfaces']-f['counts']['rough_fallbacks'],0)
        self.assertGreater(o['reflections'],0);self.assertGreater(o['transmissions'],0);self.assertGreater(m['null_events'],0)

    def test_matched_rough_uses_identity_derivative_and_preserves_Beer(self):
        import numpy as np
        helper,plain,rough,frame,camera=self.rough_fixture(ior=1.,roughness=.3)
        lib=Path(os.environ['PHYMEO_NATIVE_FULL_FOOTPRINT_DLL'])
        with patch.dict(os.environ,{'PHYMEO_NATIVE_GGX_DLL':str(lib),'PHYMEO_NATIVE_GGX_DEVICE_INDEX':os.environ.get('PHYMEO_NATIVE_FOOTPRINT_DEVICE_INDEX','1')}):
            reference=helper.open(plain,dielectric_mode='smooth',texture_filtering='legacy')
        actual=self.open_rough(helper,rough);helper.shot(reference,frame,camera);helper.shot(actual,frame,camera)
        np.testing.assert_allclose(np.frombuffer(actual.read_linear_batch()['data'],'<f4'),np.frombuffer(reference.read_linear_batch()['data'],'<f4'),atol=2e-6,rtol=1e-6)
        f=actual.diagnostics()['device']['resident_footprint_info']
        self.assertGreater(f['counts']['rough_interfaces'],0);self.assertEqual(f['counts']['rough_latent_evaluations'],0)
        self.assertEqual(f['counts']['rough_fallbacks'],0)
        guide=helper.guide64(actual.read_denoising_guides());np.testing.assert_array_equal(guide[:,:,12],0)

    def test_mixed_r0_and_rough_nested_stack_retains_global_Ns_contract(self):
        import test_native_microfacet_device as module
        from phymeo_rendering.assets import DielectricMaterial
        helper=module.NativeMicrofacetDevice(methodName='runTest');helper.setUp();self.addCleanup(helper.doCleanups)
        scene=module.fixture.nested_scene(helper.root/'nested',matched_ior=False)
        scene=replace(scene,materials=tuple(replace(m,roughness=.15) if isinstance(m,DielectricMaterial) and m.id=='air' else m for m in scene.materials))
        frame,camera=module.fixture.exposure(scene,width=20,height=16);owner=self.open_rough(helper,scene)
        helper.shot(owner,frame,camera);helper.guide64(owner.read_denoising_guides())
        d=owner.diagnostics()['device'];f=d['resident_footprint_info'];m=d['resident_dielectric_microfacet_info'];o=d['resident_dielectric_info']
        self.assertEqual(o['fatal_flags'],0);self.assertTrue(f['counters_valid'])
        self.assertEqual(d['resident_dielectric_camera_info']['smooth_normals'],1)
        self.assertGreater(o['boundary_events'],m['rough_events']);self.assertGreater(m['rough_events'],0)
        self.assertGreater(f['counts']['rough_interfaces'],0)

if __name__=='__main__':unittest.main()
