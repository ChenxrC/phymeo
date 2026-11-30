"""Opt-in actual GPU raw/mean arithmetic, sequence and failure lifecycle."""
from dataclasses import replace
import importlib.util
import math,os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from phymeo_rendering.backends import UnsupportedRequestError
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.assets import DielectricMaterial,Material
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest,RenderPath
from phymeo_rendering.scene import VisualScene,Instance,Pose,DirectionalLight
from phymeo_rendering.studio import StudioLighting
spec=importlib.util.spec_from_file_location('accum_fixture',Path(__file__).parents[1]/'examples/_dielectric_scene.py')
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)

@unittest.skipUnless(os.environ.get('PHYMEO_NATIVE_ACCUMULATION_DLL'),'explicit dielectric accumulation GPU slot')
class DielectricAccumulationDevice(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.owners=[];self.addCleanup(self.close_all)

    def close_all(self):
        for owner in reversed(self.owners):
            owner.close();info=owner.diagnostics()['device']
            self.assertEqual(info['validation_errors'],0);self.assertEqual(info['validation_warnings'],0)
            telemetry=info['resident_telemetry'];self.assertEqual(telemetry['allocation_count'],telemetry['free_count'])
        if self.owners:
            for name in ('live_contexts','live_resources','live_frames'):
                self.assertEqual(self.owners[-1].diagnostics()['device'][name],0)

    def open(self,scene,**extra):
        p=Path(os.environ['PHYMEO_NATIVE_ACCUMULATION_DLL'])
        options=dict(library_path=p,resident=True,shadow_mode='ray_query',linear_output=True,
            dielectric_mode='smooth',dielectric_camera_samples=4,dielectric_samples=4,dielectric_accumulation=True,
            validation=True,device_index=1,studio=StudioLighting(environment_radiance=1.,panel_strength=0.))
        options.update(extra);owner=NativeBackend(**options).open_scene(scene);self.owners.append(owner);return owner

    def edge(self):
        mesh=fixture.box(self.root,'edge',(-.1,-.1,-3.),(.0005,.1,-2.))
        m=DielectricMaterial('black',(1.,)*3,0.,0.,ior=1.,attenuation_color=(0.,)*3,attenuation_distance=1.)
        scene=VisualScene('accum-edge',(mesh,),(m,),(Instance(7,'edge','black','edge'),))
        frame,camera=fixture.exposure(scene,width=16,height=12)
        return scene,frame,replace(camera,fx_px=1000.,fy_px=1000.)

    def shot(self,owner,frame,camera,channels=tuple(Channel)):
        result=owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,channels))
        return {p.channel:p.data for p in result.planes}

    def values(self,read):
        return np.frombuffer(read['data'],'<f4').reshape(read['height'],read['width'],4).copy()

    def test_independent_batches_gpu_mean_and_one_display(self):
        scene,frame,camera=self.edge();owner=self.open(scene,exposure=1.5)
        batches=[];sensors=None
        for i in range(4):
            planes=self.shot(owner,frame,camera);raw=owner.read_linear_batch();batches.append(self.values(raw))
            self.assertEqual(raw['batch_index'],i)
            mean=owner.read_linear_mean();self.assertEqual(mean['batches'],i+1)
            np.testing.assert_allclose(self.values(mean),np.mean(batches,axis=0),rtol=2e-6,atol=2e-6)
            now={c:planes[c] for c in (Channel.FORWARD_DEPTH,Channel.INSTANCE_ID,Channel.VALID)}
            if sensors is None:sensors=now
            else:self.assertEqual(sensors,now)
        self.assertTrue(any(not np.array_equal(batches[0],x) for x in batches[1:]))
        linear=np.clip(self.values(mean)[...,:3]*1.5,0.,1.)
        encoded=np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)
        actual=np.frombuffer(planes[Channel.RGB],np.uint8).reshape(12,16,3)
        self.assertLessEqual(float(np.abs(np.rint(encoded*255)-actual).max()),1.)
        self.assertIn('accumulated mean',owner.diagnostics()['last_request']['rgb_source'])
        with self.assertRaises(UnsupportedRequestError):owner.read_linear_frame()
        owner.reset_accumulation()
        with self.assertRaises(UnsupportedRequestError):owner.read_linear_batch()
        self.shot(owner,frame,camera)
        np.testing.assert_array_equal(self.values(owner.read_linear_batch()),batches[0])
        np.testing.assert_array_equal(self.values(owner.read_linear_mean()),batches[0])

    def test_sensor_resize_state_and_light_resets(self):
        scene,frame,camera=self.edge();owner=self.open(scene)
        self.shot(owner,frame,camera);raw0=owner.read_linear_batch()['data']
        self.shot(owner,frame,camera);raw=owner.read_linear_batch()['data'];mean=owner.read_linear_mean()['data']
        self.shot(owner,frame,replace(camera,width=14,height=10),(Channel.INSTANCE_ID,))
        self.assertEqual(raw,owner.read_linear_batch()['data']);self.assertEqual(mean,owner.read_linear_mean()['data'])
        self.shot(owner,frame,camera);self.assertEqual(owner.read_linear_mean()['batches'],3)
        key=replace(frame.key,revision=1,tick=1);moved=replace(frame,key=key,time_s=1.);changed=replace(camera,frame_key=key)
        self.shot(owner,moved,changed)
        self.assertEqual(owner.read_linear_mean()['batches'],1);self.assertEqual(owner.read_linear_batch()['data'],raw0)
        self.shot(owner,moved,changed);owner.set_directional_lights((DirectionalLight((0.,0.,-1.),(1.,1.,1.)),))
        with self.assertRaises(UnsupportedRequestError):owner.read_linear_mean()
        self.shot(owner,moved,changed);self.assertEqual(owner.read_linear_mean()['batches'],1)

    def test_host_and_gpu_failure_discard_previous_raw_and_mean(self):
        scene=fixture.slab_scene(self.root,ior=1.5);frame,camera=fixture.exposure(scene,width=32,height=24)
        owner=self.open(scene);self.shot(owner,frame,camera);self.shot(owner,frame,camera)
        wrong=replace(frame,key=replace(frame.key,scene_key='wrong'))
        with self.assertRaises((ValueError,UnsupportedRequestError)):
            self.shot(owner,wrong,camera)
        for read in (owner.read_linear_batch,owner.read_linear_mean):
            with self.assertRaises((RuntimeError,UnsupportedRequestError)):read()
        self.shot(owner,frame,camera)
        bad=replace(camera,world_pose=Pose((0.,0.,-1.25)))
        with self.assertRaises(RuntimeError):self.shot(owner,frame,bad)
        status=owner.diagnostics()['device']['resident_dielectric_info'];self.assertNotEqual(status['fatal_flags'],0)
        for read in (owner.read_linear_batch,owner.read_linear_mean):
            with self.assertRaises((RuntimeError,UnsupportedRequestError)):read()

    def test_camera_one_accumulates_but_default_b1_remains_single_frame(self):
        scene,frame,camera=self.edge();accum=self.open(scene,dielectric_camera_samples=1)
        raws=[]
        for i in range(4):self.shot(accum,frame,camera);raws.append(accum.read_linear_batch()['data'])
        self.assertGreater(len(set(raws)),1)
        native=accum.diagnostics()['device']['resident_dielectric_accumulation_info']
        self.assertEqual(native['batches'],4);self.assertEqual(native['camera_samples'],1)
        legacy=self.open(scene,dielectric_camera_samples=1,dielectric_accumulation=False)
        self.shot(legacy,frame,camera);first=legacy.read_linear_frame()['data']
        self.shot(legacy,frame,camera);self.assertEqual(first,legacy.read_linear_frame()['data'])
        with self.assertRaises(UnsupportedRequestError):legacy.read_linear_batch()
        with self.assertRaises(UnsupportedRequestError):legacy.read_linear_mean()

    def test_fresnel_paths_advance_against_constant_reflected_transmitted_fields(self):
        plate=fixture.box(self.root,'plate',(-4.,-4.,-1.5),(4.,4.,-1.))
        board=fixture.quad(self.root,'board',-4.,4.,-4.,4.,-3.)
        materials=(DielectricMaterial('glass',(1.,)*3,0.,0.,ior=1.5),Material('black',(0.,)*3,1.,1.))
        scene=VisualScene('fresnel-sequence',(plate,board),materials,
            (Instance(7,'plate','glass','plate'),Instance(21,'board','black','board')))
        frame,camera=fixture.exposure(scene,width=32,height=24)
        # Nearly normal incidence makes camera jitter irrelevant to the
        # constant white reflected field / black transmitted terminal field.
        camera=replace(camera,fx_px=10000.,fy_px=10000.)
        owner=self.open(scene,dielectric_camera_samples=1,dielectric_samples=4)
        raws=[];reflections=[]
        for i in range(4):
            self.shot(owner,frame,camera);raws.append(self.values(owner.read_linear_batch()))
            reflections.append(owner.diagnostics()['device']['resident_dielectric_info']['reflections'])
        self.assertGreater(len(set(reflections)),1)
        self.assertGreater(max(float(np.abs(raws[0]-x).max()) for x in raws[1:]),.05)
        np.testing.assert_allclose(self.values(owner.read_linear_mean()),np.mean(raws,axis=0),rtol=2e-6,atol=2e-6)

if __name__=='__main__':unittest.main()
