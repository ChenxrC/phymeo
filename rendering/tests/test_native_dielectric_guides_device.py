"""Opt-in real GPU guide oracles. Never enables a GPU merely by discovery.

Set PHYMEO_NATIVE_GUIDES_DLL only after root grants the single GPU slot.
Optional PHYMEO_NATIVE_GUIDES_SHADERS / PHYMEO_NATIVE_GUIDES_DEVICE_INDEX.
The red/green Snell target distinguishes optical terminal guides from sensors.
"""
from dataclasses import asdict, replace
import importlib.util
import math
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from phymeo_rendering.assets import Material
from phymeo_rendering.backends import UnsupportedRequestError
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest, RenderPath
from phymeo_rendering.scene import Instance, Pose, VisualScene
from phymeo_rendering.studio import StudioLighting

spec=importlib.util.spec_from_file_location('guide_device_fixture',Path(__file__).parents[1]/'examples/_dielectric_scene.py')
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)


@unittest.skipUnless(os.environ.get('PHYMEO_NATIVE_GUIDES_DLL'),'explicit dielectric guides GPU slot')
class DielectricGuidesDevice(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np=np
        self.temp=TemporaryDirectory(prefix='phymeo-guides-');self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.owners=[];self.addCleanup(self.close_all)

    def close_all(self):
        for owner in reversed(self.owners):
            owner.close();info=owner.diagnostics()['device']
            self.assertEqual(info['validation_errors'],0)
            self.assertEqual(info['validation_warnings'],0)
            telemetry=info['resident_telemetry']
            self.assertEqual(telemetry['allocation_count'],telemetry['free_count'])
        if self.owners:
            for key in ('live_contexts','live_frames','live_resources'):
                self.assertEqual(self.owners[-1].diagnostics()['device'][key],0,key)

    def open(self,scene,**extra):
        path=Path(os.environ['PHYMEO_NATIVE_GUIDES_DLL'])
        options=dict(library_path=path,
            shader_directory=Path(os.environ.get('PHYMEO_NATIVE_GUIDES_SHADERS',str(path.parent))),
            device_index=int(os.environ.get('PHYMEO_NATIVE_GUIDES_DEVICE_INDEX','1')),
            resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='smooth',
            dielectric_camera_samples=4,dielectric_samples=8,dielectric_max_events=16,
            dielectric_accumulation=True,dielectric_guides=True,validation=True,
            studio=StudioLighting(environment_radiance=1.,panel_strength=0.))
        options.update(extra)
        owner=NativeBackend(**options).open_scene(scene);self.owners.append(owner);return owner

    def shot(self,owner,frame,camera,channels=tuple(Channel)):
        capture=owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,channels))
        return {p.channel:p.data for p in capture.planes}

    def guides(self,read):
        self.assertEqual(read['format'],'DIELECTRIC_GUIDES48F32_LE')
        self.assertEqual(read['record_stride'],48)
        self.assertEqual(read['normal_space'],'world')
        self.assertFalse(read['normal_normalized_after_average'])
        self.assertFalse(read['clean_aux']);self.assertTrue(read['noisy'])
        values=self.np.frombuffer(read['data'],'<f4').reshape(read['height'],read['width'],12).copy()
        self.assertTrue(self.np.isfinite(values).all())
        coverage=values[...,3]
        self.assertTrue((coverage>=-2e-6).all());self.assertTrue((coverage<=1+2e-6).all())
        self.np.testing.assert_allclose(coverage+values[...,8:].sum(axis=-1),1.,rtol=0.,atol=2e-5)
        self.assertTrue((values[...,:3]>=-2e-6).all())
        self.assertTrue((values[...,:3]<=coverage[...,None]+2e-5).all())
        self.assertTrue((self.np.abs(values[...,4:7])<=coverage[...,None]+2e-5).all())
        self.assertTrue((values[...,7]>=0.).all())
        return values

    def rgb(self,read):
        return self.np.frombuffer(read['data'],'<f4').reshape(read['height'],read['width'],4).copy()

    def opaque_scene(self):
        mesh=fixture.quad(self.root,'board',-20.,20.,-20.,20.,-3.)
        return VisualScene('guide-opaque',(mesh,),(Material('color',(.2,.4,.7),0.,1.),),
                           (Instance(21,'board','color','board'),))

    def test_snell_guides_follow_green_terminal_while_sensors_identify_glass(self):
        np=self.np
        scene=fixture.refraction_scene(self.root/'slab')
        frame,camera=fixture.exposure(scene)
        owner=self.open(scene)
        planes=self.shot(owner,frame,camera)
        read=owner.read_denoising_guides(accumulated=False);values=self.guides(read)
        record=values[48,104];coverage=float(record[3])
        self.assertGreater(coverage,.5)
        # The public record stays a total-path mean. Only the expected oracle
        # is multiplied by coverage; neither albedo nor normal is divided.
        # Rare multi-bounce side exits can legitimately reach the red card;
        # test the known two-color mixture and dominant Snell target instead
        # of assuming every sampled branch has the same terminal.
        self.assertGreater(float(record[1]),10*float(record[0]))
        np.testing.assert_allclose(record[2],coverage*.005,rtol=2e-5,atol=2e-6)
        np.testing.assert_allclose(record[0]+record[1],coverage*.805,rtol=2e-5,atol=2e-6)
        np.testing.assert_allclose(record[4:7],(0.,0.,coverage),rtol=2e-5,atol=2e-6)
        probe=(48*129+104)*4
        self.assertEqual(struct.unpack_from('<I',planes[Channel.INSTANCE_ID],probe)[0],7)
        self.assertAlmostEqual(struct.unpack_from('<f',planes[Channel.FORWARD_DEPTH],probe)[0],1.,places=5)
        self.assertEqual(read['frame_key'],asdict(frame.key));self.assertEqual(read['time_s'],frame.time_s)
        # Independent Snell segment lower bound, allowing pixel jitter. Extra
        # internal bounces can increase distance but cannot shorten this path.
        slope=.395;sin_i=slope/math.sqrt(1+slope*slope);sin_t=sin_i/1.5
        minimum=2.5*math.sqrt(1+slope*slope)+.5/math.sqrt(1-sin_t*sin_t)
        self.assertGreaterEqual(float(record[7]),coverage*minimum-2e-4)
        # Removing the plate produces a red terminal at the same probe, not
        # merely a different RGB illumination on the same guide surface.
        plain=fixture.refraction_scene(self.root/'plain',include_slab=False)
        plain_frame,plain_camera=fixture.exposure(plain)
        plain_owner=self.open(plain);self.shot(plain_owner,plain_frame,plain_camera)
        before=self.guides(plain_owner.read_denoising_guides(accumulated=False))[48,104]
        np.testing.assert_allclose(before[:4],(.8,.005,.005,1.),rtol=2e-5,atol=2e-6)

    def test_primary_opaque_and_environment_early_returns_are_not_fresnel_diluted(self):
        np=self.np;scene=self.opaque_scene();frame,camera=fixture.exposure(scene,width=16,height=12)
        for fresnel in (1,64):
            with self.subTest(fresnel=fresnel):
                owner=self.open(scene,dielectric_samples=fresnel)
                self.shot(owner,frame,camera)
                g=self.guides(owner.read_denoising_guides(accumulated=False))
                np.testing.assert_allclose(g[...,:3],np.broadcast_to((.2,.4,.7),(12,16,3)),rtol=0.,atol=2e-6)
                np.testing.assert_allclose(g[...,3],1.,rtol=0.,atol=2e-6)
                np.testing.assert_allclose(g[...,4:7],np.broadcast_to((0.,0.,1.),(12,16,3)),rtol=0.,atol=2e-6)
                self.assertTrue((g[...,7]>3.).all())
                np.testing.assert_allclose(g[...,8:],0.,rtol=0.,atol=2e-6)
        empty=VisualScene('guide-env',(),(),());ef,ec=fixture.exposure(empty,width=8,height=6)
        # camera1 is accepted only through Q03's forced unique fullscreen pass.
        sky=self.open(empty,dielectric_camera_samples=1,dielectric_samples=64)
        self.shot(sky,ef,ec);g=self.guides(sky.read_denoising_guides())
        np.testing.assert_array_equal(g[...,:8],np.zeros((6,8,8)))
        np.testing.assert_array_equal(g[...,8],np.ones((6,8)))
        np.testing.assert_array_equal(g[...,9:],np.zeros((6,8,3)))

    def test_raw_mean_arithmetic_and_guides_do_not_change_rgb_or_sensors(self):
        np=self.np;scene=self.opaque_scene();frame,camera=fixture.exposure(scene,width=16,height=12)
        guided=self.open(scene);control=self.open(scene,dielectric_guides=False)
        raw_guides=[];raw_rgb=[]
        for batch in range(2):
            planes=self.shot(guided,frame,camera);other=self.shot(control,frame,camera)
            rgb=guided.read_linear_batch();reference=control.read_linear_batch()
            np.testing.assert_allclose(self.rgb(rgb),self.rgb(reference),rtol=2e-6,atol=2e-6)
            for channel in (Channel.FORWARD_DEPTH,Channel.INSTANCE_ID,Channel.VALID):
                self.assertEqual(planes[channel],other[channel])
            raw=guided.read_denoising_guides(accumulated=False)
            mean=guided.read_denoising_guides(accumulated=True)
            self.assertEqual(raw['batch_index'],batch);self.assertEqual(mean['batch_index'],batch)
            self.assertEqual(raw['rgb_history_batches'],batch+1)
            self.assertEqual(raw['batches'],1);self.assertEqual(mean['batches'],batch+1)
            self.assertEqual(raw['frame_key'],asdict(frame.key));self.assertEqual(mean['time_s'],frame.time_s)
            raw_guides.append(self.guides(raw));raw_rgb.append(self.rgb(rgb))
            np.testing.assert_allclose(self.guides(mean),np.mean(raw_guides,axis=0),rtol=2e-6,atol=2e-6)
            np.testing.assert_allclose(self.rgb(guided.read_linear_mean()),np.mean(raw_rgb,axis=0),rtol=2e-6,atol=2e-6)
        # Jitter changes physical terminal path distance even on a uniform card.
        self.assertFalse(np.array_equal(raw_guides[0][...,7],raw_guides[1][...,7]))

    def test_world_normal_tracks_surface_rotation_not_camera_coordinates(self):
        mesh=fixture.quad(self.root,'tilted',-20.,20.,-20.,20.,0.)
        scene=VisualScene('guide-world-normal',(mesh,),(Material('color',(.2,.4,.7),0.,1.),),
                          (Instance(21,'tilted','color','tilted'),))
        half=math.radians(30)/2
        target=Pose((0.,0.,-3.),(0.,math.sin(half),0.,math.cos(half)))
        camera_half=math.radians(-10)/2
        camera_pose=Pose((0.,0.,0.),(0.,math.sin(camera_half),0.,math.cos(camera_half)))
        frame,camera=fixture.exposure(scene,width=16,height=12,camera_pose=camera_pose,poses={'tilted':target})
        owner=self.open(scene);self.shot(owner,frame,camera)
        values=self.guides(owner.read_denoising_guides())
        expected=self.np.array((.5,0.,math.sqrt(3)/2))
        self.np.testing.assert_allclose(values[...,4:7],values[...,3,None]*expected,rtol=2e-5,atol=2e-6)
        self.assertGreater(float(values[6,8,3]),.99)

    def test_sensor_resize_reset_failures_and_close_never_expose_stale_guides(self):
        scene=fixture.slab_scene(self.root,ior=1.5);frame,camera=fixture.exposure(scene,width=32,height=24)
        owner=self.open(scene)
        with self.assertRaises(UnsupportedRequestError):owner.read_denoising_guides()
        for _ in range(2):self.shot(owner,frame,camera)
        raw=owner.read_denoising_guides(accumulated=False);mean=owner.read_denoising_guides()
        self.shot(owner,frame,replace(camera,width=14,height=10),(Channel.INSTANCE_ID,))
        self.assertEqual(raw['data'],owner.read_denoising_guides(accumulated=False)['data'])
        self.assertEqual(mean['data'],owner.read_denoising_guides()['data'])
        resized=replace(camera,width=24,height=16)
        self.shot(owner,frame,resized);read=owner.read_denoising_guides()
        self.assertEqual((read['width'],read['height'],read['batches']),(24,16,1))
        owner.reset_accumulation()
        with self.assertRaises(UnsupportedRequestError):owner.read_denoising_guides()
        self.shot(owner,frame,camera)
        wrong=replace(frame,key=replace(frame.key,scene_key='wrong'))
        with self.assertRaises((ValueError,UnsupportedRequestError)):self.shot(owner,wrong,camera)
        for accumulated in (False,True):
            with self.assertRaises((RuntimeError,UnsupportedRequestError)):
                owner.read_denoising_guides(accumulated=accumulated)
        self.shot(owner,frame,camera)
        # Real fatal: inside glass without the required explicit camera seed.
        with self.assertRaises(RuntimeError):
            self.shot(owner,frame,replace(camera,world_pose=Pose((0.,0.,-1.25))))
        for accumulated in (False,True):
            with self.assertRaises((RuntimeError,UnsupportedRequestError)):
                owner.read_denoising_guides(accumulated=accumulated)
        owner.close()
        with self.assertRaises((RuntimeError,UnsupportedRequestError)):owner.read_denoising_guides()


if __name__=='__main__':unittest.main()
