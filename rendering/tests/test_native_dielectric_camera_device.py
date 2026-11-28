"""Real fullscreen coverage, HDR integration and immutable center sensors."""
from dataclasses import replace
import importlib.util
import math,os,struct
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from phymeo_rendering.assets import Material,DielectricMaterial
from phymeo_rendering.backends import BackendUnavailableError
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.cameras import Camera
from phymeo_rendering.scene import VisualScene,Instance
from phymeo_rendering.studio import StudioLighting
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest,RenderPath
spec=importlib.util.spec_from_file_location('camera_fixture',Path(__file__).parents[1]/'examples/_dielectric_scene.py')
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)

@unittest.skipUnless(os.environ.get('PHYMEO_NATIVE_CAMERA_DLL'),'explicit camera-sampling GPU slot')
class CameraSamplingDevice(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.owners=[];self.addCleanup(self.close_all)

    def close_all(self):
        for owner in self.owners:
            owner.close();info=owner.diagnostics()['device']
            self.assertEqual(info['validation_errors'],0);self.assertEqual(info['validation_warnings'],0)
            telemetry=info['resident_telemetry'];self.assertEqual(telemetry['allocation_count'],telemetry['free_count'])
        if self.owners:
            info=self.owners[-1].diagnostics()['device']
            for name in ('live_contexts','live_frames','live_resources'):self.assertEqual(info[name],0)

    def open(self,scene,**extra):
        p=Path(os.environ['PHYMEO_NATIVE_CAMERA_DLL'])
        options=dict(library_path=p,resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='smooth',
            dielectric_samples=1,dielectric_camera_samples=64,device_index=int(os.environ.get('PHYMEO_NATIVE_DEVICE_INDEX','1')),validation=True,
            studio=StudioLighting(environment_radiance=1.,panel_strength=0.))
        options.update(extra);owner=NativeBackend(**options).open_scene(scene);self.owners.append(owner);return owner

    def edge(self,absorbing=True):
        # At z=-2, the positive-x edge projects to x=8.25. Pixel8 has its
        # center in the background but precisely 1/4 object area.
        mesh=fixture.box(self.root,'edge',(-.1,-.1,-3.),(.0005,.1,-2.))
        material=(DielectricMaterial('black',(1.,)*3,0.,0.,ior=1.,attenuation_color=(0.,)*3,attenuation_distance=1.)
                  if absorbing else Material('black',(0.,)*3,0.,1.))
        scene=VisualScene('coverage-'+str(absorbing),(mesh,),(material,),(Instance(7,'edge','black','edge'),))
        frame,camera=fixture.exposure(scene,width=16,height=12)
        camera=replace(camera,fx_px=1000.,fy_px=1000.)
        return scene,frame,camera

    def capture(self,owner,frame,camera,channels=tuple(Channel)):
        result=owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,channels))
        return {p.channel:p.data for p in result.planes}

    def pixel(self,owner,x,y):
        raw=owner.read_linear_frame();return struct.unpack_from('<4f',raw['data'],16*(y*raw['width']+x))

    def test_center_background_receives_true_transparent_subpixel_coverage(self):
        scene,frame,camera=self.edge();legacy=self.open(scene,dielectric_camera_samples=1)
        baseline=self.capture(legacy,frame,camera)
        aa=self.open(scene);actual=self.capture(aa,frame,camera)
        for channel in (Channel.FORWARD_DEPTH,Channel.INSTANCE_ID,Channel.VALID):self.assertEqual(actual[channel],baseline[channel])
        offset=6*16+8
        self.assertEqual(actual[Channel.VALID][offset],0)
        self.assertEqual(struct.unpack_from('<I',actual[Channel.INSTANCE_ID],offset*4)[0],0)
        for c in self.pixel(aa,8,6)[:3]:self.assertAlmostEqual(c,.75,delta=.003)
        for c in self.pixel(legacy,8,6)[:3]:self.assertAlmostEqual(c,1.,places=6)
        q=aa.diagnostics()['device']['resident_dielectric_camera_info']
        self.assertEqual(q['nominal_camera_rays'],16*12*64)
        self.assertEqual(q['paths_per_pixel'],64)
        self.assertEqual(q['rgb_captures'],1)

    def test_opaque_subpixel_coverage_and_raw_mean_precede_display(self):
        scene,frame,camera=self.edge(absorbing=False)
        owner=self.open(scene,exposure=2.)
        planes=self.capture(owner,frame,camera)
        inside=self.pixel(owner,6,6)[0];edge=self.pixel(owner,8,6)[0]
        self.assertAlmostEqual(edge,.75+.25*inside,delta=.003)
        raw=owner.read_linear_frame()
        for i,pixel in enumerate(struct.iter_unpack('<4f',raw['data'])):
            for c in range(3):
                x=min(1.,max(0.,pixel[c]*2.));encoded=12.92*x if x<=.0031308 else 1.055*x**(1/2.4)-.055
                self.assertLessEqual(abs(round(encoded*255)-planes[Channel.RGB][3*i+c]),1)

    def test_seed_replay_sensor_only_and_ns_only_counter(self):
        scene,frame,camera=self.edge();owner=self.open(scene,dielectric_camera_samples=16,dielectric_samples=4)
        first=self.capture(owner,frame,camera);raw=owner.read_linear_frame()['data']
        second=self.capture(owner,frame,camera)
        self.assertEqual(first,second);self.assertEqual(raw,owner.read_linear_frame()['data'])
        self.capture(owner,frame,camera,(Channel.INSTANCE_ID,))
        self.assertEqual(raw,owner.read_linear_frame()['data'])
        q=owner.diagnostics()['device']['resident_dielectric_camera_info'];self.assertEqual(q['rgb_captures'],2)
        ns=self.open(scene,dielectric_camera_samples=1,dielectric_smooth_normals=True)
        self.capture(ns,frame,camera)
        self.assertEqual(ns.diagnostics()['device']['resident_dielectric_camera_info']['rgb_captures'],1)

if __name__=='__main__':unittest.main()
