"""Real fullscreen coverage, HDR integration and immutable center sensors."""
from dataclasses import replace
import ctypes as ct
from unittest.mock import patch
import importlib.util
import hashlib,math,os,struct
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from phymeo_rendering.assets import Material,DielectricMaterial
from phymeo_rendering.backends import BackendUnavailableError
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.cameras import Camera
from phymeo_rendering.scene import VisualScene,Instance,Pose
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

    def test_film_frame112_shared_edge_reflection_preserves_strict_stack(self):
        import numpy as np
        from phymeo_rendering.environment import RadianceEnvironment
        examples=Path(__file__).parents[1]/'examples'
        spec=importlib.util.spec_from_file_location('camera_look_at',examples/'_panda_scene.py')
        panda=importlib.util.module_from_spec(spec);spec.loader.exec_module(panda)
        scene,base=fixture.demo_scene(self.root/'film112')
        hdr=examples/'materials/university_workshop_1k.hdr'
        environment=(RadianceEnvironment(str(hdr.resolve()),hashlib.sha256(hdr.read_bytes()).hexdigest(),
            strength=.075,yaw_degrees=25.,face_size=128) if hdr.exists() else None)
        studio=StudioLighting(center_m=(0.,0.,-3.),scale_m=1.2,panel_strength=.8,
            environment_radiance=.35,environment_map=environment)
        index=112;t=index/30.;phase=2*math.pi*t/10.;dy=.045*math.sin(phase)
        poses=dict(base,water=Pose((-.72,dy,-3.)),bubble=Pose((-.60,dy+.08,-2.90)),glass=Pose((.72,-dy*.6,-3.)))
        eye=(.20*math.sin(phase),.10*math.cos(phase),.06*math.sin(phase*.5))
        frame,camera=fixture.exposure(scene,width=960,height=540,revision=index,time_s=t,
            camera_pose=panda.look_at(eye,(0.,0.,-3.),(0.,1.,0.)),poses=poses)
        owner=self.open(scene,dielectric_camera_samples=16,dielectric_samples=8,dielectric_max_events=32,
            dielectric_smooth_normals=True,studio=studio,display_transform='pbr-neutral',exposure=1.5)
        self.capture(owner,frame,camera)
        values=np.frombuffer(owner.read_linear_frame()['data'],'<f4')
        self.assertTrue(np.isfinite(values).all());self.assertTrue((values>=0).all())
        status=owner.diagnostics()['device']['resident_dielectric_info']
        self.assertEqual(status['fatal_flags'],0)
        self.assertEqual(status['spawn_abi_version'],1)
        self.assertTrue(status['counters_valid'])
        self.assertGreater(status['normal_fallbacks'],0)
        self.assertLess(status['normal_fallbacks'],status['boundary_events']//10)

    def test_resolved_thin_glass_retains_both_interfaces(self):
        import numpy as np
        mesh=fixture.box(self.root,'thin',(-4.,-4.,-1.0001),(4.,4.,-1.))
        material=DielectricMaterial('glass',(1.,)*3,0.,0.,ior=1.5)
        scene=VisualScene('resolved-thin',(mesh,),(material,),(Instance(7,'thin','glass','thin'),))
        frame,camera=fixture.exposure(scene,width=32,height=24)
        owner=self.open(scene,dielectric_camera_samples=4,dielectric_samples=4,dielectric_max_events=16)
        planes=self.capture(owner,frame,camera)
        values=np.frombuffer(owner.read_linear_frame()['data'],'<f4').reshape(24,32,4)
        np.testing.assert_allclose(values[...,:3],1.,atol=.005,rtol=.005)
        self.assertTrue(all(planes[Channel.VALID]))
        status=owner.diagnostics()['device']['resident_dielectric_info']
        self.assertEqual(status['fatal_flags'],0)
        self.assertGreater(status['reflections'],0)
        self.assertGreater(status['boundary_events'],1.7*status['paths'])

    def test_seeded_cube_dihedral_tir_keeps_adjacent_faces(self):
        import numpy as np
        mesh=fixture.box(self.root,'corner',(-1.,-1.,-1.),(1.,1.,1.))
        material=DielectricMaterial('glass',(1.,)*3,0.,0.,ior=1.5)
        scene=VisualScene('dihedral-corner',(mesh,),(material,),(Instance(7,'corner','glass','corner'),))
        pose=Pose(orientation_xyzw=(0.,-math.sin(math.pi/8),0.,math.cos(math.pi/8)))
        frame,camera=fixture.exposure(scene,width=32,height=24,camera_pose=pose)
        camera=replace(camera,fx_px=10000.,fy_px=10000.)
        owner=self.open(scene,dielectric_camera_samples=4,dielectric_samples=4,
            dielectric_max_events=32,dielectric_camera_media=(7,))
        self.capture(owner,frame,camera)
        status=owner.diagnostics()['device']['resident_dielectric_info']
        self.assertEqual(status['fatal_flags'],0)
        self.assertGreater(status['tir'],0)
        self.assertGreater(status['event_limit_terminations'],0)
        self.assertEqual(status['stack_peak'],1)
        values=np.frombuffer(owner.read_linear_frame()['data'],'<f4').reshape(24,32,4)
        np.testing.assert_array_equal(values[...,:3],0.)

    def test_large_translation_and_explicit_nonuniform_scale_rejection(self):
        import numpy as np
        mesh=fixture.box(self.root,'translated',(-.5,-.5,-.5),(.5,.5,.5))
        material=DielectricMaterial('glass',(1.,)*3,0.,0.,ior=1.5)
        scene=VisualScene('translated',(mesh,),(material,),(Instance(7,'translated','glass','glass'),))
        frame,camera=fixture.exposure(scene,width=32,height=24,camera_pose=Pose((10000.,-10000.,0.)),
            poses={'glass':Pose((10000.,-10000.,-3.))})
        owner=self.open(scene,dielectric_camera_samples=4,dielectric_samples=4)
        try:
            self.capture(owner,frame,camera)
        except RuntimeError as error:
            # Ten-kilometre FP32 conditioning may be unresolvable. A strict
            # numerical/stack rejection is acceptable; no bad HDR is published.
            self.assertIn('dielectric transport failed',str(error))
            status=owner.diagnostics()['device']['resident_dielectric_info']
            self.assertNotEqual(status['fatal_flags'],0)
            self.assertFalse(status['counters_valid'])
            with self.assertRaises(RuntimeError):owner.read_linear_frame()
        else:
            status=owner.diagnostics()['device']['resident_dielectric_info']
            self.assertEqual(status['fatal_flags'],0)
            self.assertGreater(status['reflections'],0)
            # Every accepted reflection evaluated a finite positive margin;
            # undefined/nonpositive values cause fatal8 rather than bad output.
            values=np.frombuffer(owner.read_linear_frame()['data'],'<f4')
            self.assertTrue(np.isfinite(values).all());self.assertTrue((values>=0).all())
        self.assertEqual(status['spawn_abi_version'],1)
        unsupported=self.open(scene,dielectric_camera_samples=4,dielectric_samples=4)
        matrix=(ct.c_float*16)(2.,0.,0.,0.,0.,.5,0.,0.,0.,0.,1.5,0.,10000.,-10000.,-3.,1.)
        # Test the private native transform boundary: the public Pose API is
        # rigid, and the C++ renderer explicitly rejects scale/shear as well.
        with patch('phymeo_rendering.backends.native._instance_matrices',return_value=matrix):
            with self.assertRaisesRegex(RuntimeError,'scale/shear is unsupported'):
                self.capture(unsupported,frame,camera)
        with self.assertRaises(RuntimeError):unsupported.read_linear_frame()

if __name__=='__main__':unittest.main()
