"""Opt-in actual GPU held-out pilot, skip/count/mean and failure oracles."""
from dataclasses import replace
import importlib.util,json,os,struct
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from phymeo_rendering.backends import UnsupportedRequestError
from phymeo_rendering.backends.native import NativeBackend,DielectricAdaptiveSampling
from phymeo_rendering.assets import DielectricMaterial,Material
from phymeo_rendering.scene import VisualScene,Instance,Pose
from phymeo_rendering.studio import StudioLighting
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest,RenderPath
spec=importlib.util.spec_from_file_location('adaptive_fixture',Path(__file__).parents[1]/'examples/_dielectric_scene.py')
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)

@unittest.skipUnless(os.environ.get('PHYMEO_NATIVE_ADAPTIVE_DLL'),'explicit adaptive GPU slot')
class DielectricAdaptiveDevice(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np=np;self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.owners=[];self.rows=[];self.addCleanup(self.close_all)

    def close_all(self):
        for owner in reversed(self.owners):
            owner.close();info=owner.diagnostics()['device']
            self.assertEqual(info['validation_errors'],0);self.assertEqual(info['validation_warnings'],0)
            telemetry=info['resident_telemetry'];self.assertEqual(telemetry['allocation_count'],telemetry['free_count'])
        if self.owners:
            for name in ('live_contexts','live_resources','live_frames'):
                self.assertEqual(self.owners[-1].diagnostics()['device'][name],0)
        output=os.environ.get('PHYMEO_NATIVE_ADAPTIVE_OUTPUT')
        if output:
            path=Path(output);path.mkdir(parents=True,exist_ok=True)
            (path/(self._testMethodName+'.json')).write_text(json.dumps(dict(test=self.id(),records=self.rows,
                source='actual native GPU; no host optical composition',validation='zero errors/warnings; resources zero'),indent=2),encoding='utf-8')

    def open(self,scene,**extra):
        p=Path(os.environ['PHYMEO_NATIVE_ADAPTIVE_DLL'])
        args=dict(library_path=p,resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='smooth',
            dielectric_accumulation=True,dielectric_guides=True,dielectric_camera_samples=4,dielectric_samples=8,
            dielectric_adaptive=DielectricAdaptiveSampling(pilot_batches=2,max_batches=8),device_index=1,validation=True,
            studio=StudioLighting(environment_radiance=1.,panel_strength=0.))
        args.update(extra);owner=NativeBackend(**args).open_scene(scene);self.owners.append(owner);return owner

    def shot(self,owner,frame,camera,channels=tuple(Channel)):
        return owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,channels))

    def rgba(self,data):
        return self.np.frombuffer(data['data'],'<f4').reshape(data['height'],data['width'],4).copy()

    def guide(self,data):
        return self.np.frombuffer(data['data'],'<f4').reshape(data['height'],data['width'],12).copy()

    def stats(self,owner):
        read=owner.read_sampling_stats();shape=(read['height'],read['width'],8)
        counts=self.np.frombuffer(read['data'],'<u4').reshape(shape)[...,:4].copy()
        moments=self.np.frombuffer(read['data'],'<f4').reshape(shape)[...,4:].copy()
        self.rows.append(dict(batch=read['batch_index'],info=read['info'],actual_count_min=int(counts[...,0].min()),
            actual_count_max=int(counts[...,0].max()),active_pixels=int(counts[...,3].sum())))
        return read,counts,moments

    def test_constant_pixels_really_skip_and_exploration_resumes(self):
        np=self.np;scene=VisualScene('adaptive-env',(),(),());frame,camera=fixture.exposure(scene,width=8,height=6)
        owner=self.open(scene);previous_rays=0;last_mean=None
        for index in range(8):
            self.shot(owner,frame,camera);read,c,m=self.stats(owner);info=read['info']
            expected=index+1 if index<4 else (5 if index==7 else 4)
            np.testing.assert_array_equal(c[...,0],expected);np.testing.assert_array_equal(c[...,1],4);np.testing.assert_array_equal(c[...,2],2)
            active=index<4 or index==7;np.testing.assert_array_equal(c[...,3],int(active))
            self.assertEqual(info['pilot_subcaptures'],2);self.assertEqual(info['production_subcaptures'],index+1)
            self.assertEqual(info['pilot_camera_rays'],2*8*6*4)
            mean=owner.read_linear_mean();np.testing.assert_array_equal(self.rgba(mean),1.)
            if active:
                raw=owner.read_linear_batch();self.assertFalse(raw['raw_is_partial']);np.testing.assert_array_equal(self.rgba(raw)[...,3],1.)
            else:
                self.assertEqual(info['last_active_pixels'],0);self.assertEqual(info['production_camera_rays'],previous_rays)
                self.assertEqual(mean['data'],last_mean)
                native=owner.diagnostics()['device']['resident_dielectric_info']
                for name in ('paths','ray_queries','shadow_queries'):self.assertEqual(native[name],0)
                with self.assertRaises(UnsupportedRequestError):owner.read_linear_batch()
                with self.assertRaises(UnsupportedRequestError):owner.read_denoising_guides(accumulated=False)
                raw=owner.read_linear_batch(allow_partial=True);self.assertTrue(raw['raw_is_partial'])
                np.testing.assert_array_equal(self.rgba(raw),0.)
                np.testing.assert_array_equal(self.guide(owner.read_denoising_guides(accumulated=False,allow_partial=True)),0.)
            guide=self.guide(owner.read_denoising_guides());np.testing.assert_array_equal(guide[...,8],1.)
            previous_rays=info['production_camera_rays'];last_mean=mean['data']
        self.assertEqual(previous_rays,5*8*6*4)
        with self.assertRaises(UnsupportedRequestError):self.shot(owner,frame,camera)
        with self.assertRaises(UnsupportedRequestError):owner.read_sampling_stats()
        owner.reset_accumulation();self.shot(owner,frame,camera);read,c,m=self.stats(owner)
        np.testing.assert_array_equal(c[...,0],1);self.assertEqual(read['info']['pilot_subcaptures'],2)

    def test_noisy_pixel_means_use_actual_production_counts_not_pilot_or_global(self):
        np=self.np
        plate=fixture.box(self.root,'plate',(-4.,-4.,-1.5),(4.,4.,-1.))
        board=fixture.quad(self.root,'board',-4.,4.,-4.,4.,-3.)
        mats=(DielectricMaterial('glass',(1.,)*3,0.,0.,ior=1.5),Material('black',(0.,)*3,1.,1.))
        scene=VisualScene('adaptive-noise',(plate,board),mats,(Instance(7,'plate','glass','plate'),Instance(21,'board','black','board')))
        frame,camera=fixture.exposure(scene,width=32,height=24);camera=replace(camera,fx_px=10000.,fy_px=10000.)
        cfg=DielectricAdaptiveSampling(pilot_batches=2,max_batches=8,absolute_error=1e-5,relative_error=0.)
        owner=self.open(scene,dielectric_adaptive=cfg);control=self.open(scene,dielectric_adaptive=False)
        rgb_mean=np.zeros((24,32,3),dtype='float64');guide_mean=np.zeros((24,32,12),dtype='float64');counts=np.zeros((24,32),dtype='uint32')
        ray_queries=0;paths=0;camera_rays=0
        for index in range(8):
            self.shot(owner,frame,camera);read,c,m=self.stats(owner);active=c[...,3].astype(bool)
            raw=self.rgba(owner.read_linear_batch(allow_partial=True));g=self.guide(owner.read_denoising_guides(accumulated=False,allow_partial=True))
            if index==0:
                self.shot(control,frame,camera)
                np.testing.assert_array_equal(raw,self.rgba(control.read_linear_batch()))
                np.testing.assert_array_equal(self.rgba(owner.read_linear_mean()),raw)
                np.testing.assert_array_equal(self.guide(owner.read_denoising_guides()),g)
            counts[active]+=1
            rgb_mean[active]+=(raw[active,:3]-rgb_mean[active])/counts[active,None]
            guide_mean[active]+=(g[active]-guide_mean[active])/counts[active,None]
            np.testing.assert_array_equal(counts,c[...,0])
            np.testing.assert_array_equal(raw[...,3],active.astype('float32'))
            np.testing.assert_allclose(self.rgba(owner.read_linear_mean())[...,:3],rgb_mean,rtol=3e-6,atol=3e-6)
            np.testing.assert_allclose(self.guide(owner.read_denoising_guides()),guide_mean,rtol=3e-6,atol=3e-6)
            np.testing.assert_array_equal(raw[~active],0.);np.testing.assert_array_equal(g[~active],0.)
            native=owner.diagnostics()['device']['resident_dielectric_info'];ray_queries+=native['ray_queries'];paths+=native['paths'];camera_rays+=int(active.sum())*4
            self.assertEqual(read['info']['production_ray_queries'],ray_queries);self.assertEqual(read['info']['production_paths'],paths)
            self.assertEqual(read['info']['production_camera_rays'],camera_rays)
            self.assertEqual(read['info']['production_nominal_fresnel_paths'],camera_rays*8)
        self.assertTrue((c[...,1]==4).any());self.assertTrue((c[...,1]==8).any())
        self.assertLess(camera_rays,8*32*24*4)
        self.assertGreater(read['info']['pilot_paths'],0)

    def test_sensor_resize_state_reset_and_host_failure_preserve_identity(self):
        scene=VisualScene('adaptive-state',(),(),());frame,camera=fixture.exposure(scene,width=8,height=6);owner=self.open(scene)
        self.shot(owner,frame,camera);first=owner.read_linear_mean()['data'];stats=owner.read_sampling_stats()['data']
        self.shot(owner,frame,replace(camera,width=10,height=8),(Channel.INSTANCE_ID,))
        self.assertEqual(first,owner.read_linear_mean()['data']);self.assertEqual(stats,owner.read_sampling_stats()['data'])
        key=replace(frame.key,revision=1,tick=1);changed=replace(frame,key=key,time_s=1.);new_camera=replace(camera,frame_key=key,width=10,height=8)
        self.shot(owner,changed,new_camera);read,c,m=self.stats(owner)
        self.assertEqual(read['frame_key']['revision'],1);self.assertEqual(read['info']['pilot_subcaptures'],2)
        self.assertEqual(read['info']['production_subcaptures'],1)
        wrong=replace(changed,key=replace(key,scene_key='wrong'))
        with self.assertRaises((ValueError,UnsupportedRequestError)):self.shot(owner,wrong,new_camera)
        for read in (owner.read_sampling_stats,owner.read_linear_mean,owner.read_denoising_guides):
            with self.assertRaises((RuntimeError,UnsupportedRequestError)):read()

    def test_gpu_failure_in_private_pilot_cannot_publish_old_history(self):
        scene=fixture.slab_scene(self.root,ior=1.5);frame,camera=fixture.exposure(scene,width=16,height=12)
        owner=self.open(scene);self.shot(owner,frame,camera)
        bad=replace(camera,world_pose=Pose((0.,0.,-1.25)))
        with self.assertRaises(RuntimeError):self.shot(owner,frame,bad)
        self.assertGreater(owner.diagnostics()['device']['resident_dielectric_info']['fatal_flags'],0)
        for read in (owner.read_sampling_stats,owner.read_linear_batch,owner.read_linear_mean,owner.read_denoising_guides):
            with self.assertRaises((RuntimeError,UnsupportedRequestError)):read()

    def test_nonfinite_pilot_tolerance_is_rejected_not_min_allocated(self):
        scene=VisualScene('adaptive-overflow',(),(),());frame,camera=fixture.exposure(scene,width=8,height=6)
        cfg=DielectricAdaptiveSampling(pilot_batches=2,max_batches=8,relative_error=1e38)
        owner=self.open(scene,dielectric_adaptive=cfg,studio=StudioLighting(environment_radiance=100.,panel_strength=0.))
        with self.assertRaisesRegex(RuntimeError,'progressive shader produced'):self.shot(owner,frame,camera)
        for read in (owner.read_sampling_stats,owner.read_linear_mean,owner.read_denoising_guides):
            with self.assertRaises((RuntimeError,UnsupportedRequestError)):read()

if __name__=='__main__':unittest.main()
