"""Opt-in actual GPU dielectric gates; no image-space optical surrogate.

Set PHYMEO_NATIVE_DIELECTRIC_DLL only after the shared GPU slot is handed over.
Optional: PHYMEO_NATIVE_DIELECTRIC_SHADERS, _DEVICE_INDEX (default 1), _OUTPUT.
Sensors identify the first geometric boundary, not a refracted target.
"""
from dataclasses import replace
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.backends import UnsupportedRequestError
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest, RenderPath
from phymeo_rendering.studio import StudioLighting
from phymeo_rendering.scene import DirectionalLight, Pose

spec=importlib.util.spec_from_file_location('native_dielectric_fixture',Path(__file__).parents[1]/'examples/_dielectric_scene.py')
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
SENSORS=(Channel.FORWARD_DEPTH,Channel.INSTANCE_ID,Channel.VALID)


@unittest.skipUnless(os.environ.get('PHYMEO_NATIVE_DIELECTRIC_DLL'),'explicit native dielectric GPU slot')
class NativeDielectricDeviceTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np=np
        self.temp=TemporaryDirectory(prefix='phymeo-dielectric-'); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.receipts=[]
        self.addCleanup(self.evidence)

    def evidence(self):
        target=os.environ.get('PHYMEO_NATIVE_DIELECTRIC_OUTPUT')
        if target:
            root=Path(target)/self._testMethodName; root.mkdir(parents=True,exist_ok=True)
            (root/'receipt.json').write_text(json.dumps(dict(test=self.id(),records=self.receipts,
                sensors='first geometric boundary; no behind-surface depth/transmittance output'),indent=2),encoding='utf-8')

    def backend(self,**extra):
        library=Path(os.environ['PHYMEO_NATIVE_DIELECTRIC_DLL'])
        options=dict(library_path=library,shader_directory=Path(os.environ.get('PHYMEO_NATIVE_DIELECTRIC_SHADERS',str(library.parent))),
            resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='smooth',dielectric_max_events=16,dielectric_samples=16,dielectric_seed=0,
            device_index=int(os.environ.get('PHYMEO_NATIVE_DIELECTRIC_DEVICE_INDEX','1')),validation=True,
            studio=StudioLighting(environment_radiance=.5,panel_strength=0.))
        options.update(extra)
        return NativeBackend(**options)

    def shot(self,scene,*,camera_pose=Pose(),camera_media=(),**extra):
        frame,camera=fixture.exposure(scene,camera_pose=camera_pose)
        owner=self.backend(dielectric_camera_media=camera_media,**extra).open_scene(scene)
        try:
            capture=owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,tuple(Channel)))
            planes={p.channel:p.data for p in capture.planes}
            raw=owner.read_linear_frame()
            radiance=self.np.frombuffer(raw['data'],'<f4').reshape(camera.height,camera.width,4).copy()
            self.assertTrue(self.np.isfinite(radiance).all())
            self.assertTrue((radiance[...,:3]>=0).all())
            self.assertTrue((radiance[...,3]==1).all())
            self.receipts.append(dict(scene=scene.key,center=radiance[48,64].tolist(),probe=radiance[48,104].tolist(),
                diagnostics=owner.diagnostics()))
            return planes,radiance
        finally:
            self.close_owner(owner)

    def close_owner(self,owner):
        owner.close()
        info=owner.diagnostics()['device']
        for name in ('validation_errors','validation_warnings','live_contexts','live_resources','live_frames'):
            self.assertEqual(info[name],0,name)

    def test_matched_ior_beer_absorption_and_primary_sensor_identity(self):
        np=self.np
        baseline,base=self.shot(fixture.slab_scene(self.root/'base',ior=1.,include_slab=False))
        color=(.25,.5,.81)
        self.assertTrue((base[48,64,:3]>.01).all())
        for thickness in (.25,.75):
            with self.subTest(thickness=thickness):
                scene=fixture.slab_scene(self.root/str(thickness),thickness=thickness,ior=1.,attenuation_color=color,attenuation_distance=1.)
                planes,actual=self.shot(scene)
                # Hand-derived matched-IOR normal ray: exp(log(color)*metres).
                np.testing.assert_allclose(actual[48,64,:3]/base[48,64,:3],np.array(color)**thickness,rtol=.015,atol=.003)
                offset=48*129+64
                self.assertEqual(struct.unpack_from('<I',planes[Channel.INSTANCE_ID],offset*4)[0],7)
                self.assertAlmostEqual(struct.unpack_from('<f',planes[Channel.FORWARD_DEPTH],offset*4)[0],1.,places=5)
                self.assertEqual(planes[Channel.VALID][offset],1)
        offset=48*129+64
        self.assertEqual(struct.unpack_from('<I',baseline[Channel.INSTANCE_ID],offset*4)[0],21)

    def test_snell_parallel_plate_moves_target_but_does_not_change_primary_identity(self):
        _,baseline=self.shot(fixture.refraction_scene(self.root/'base',include_slab=False))
        planes,actual=self.shot(fixture.refraction_scene(self.root/'plate'))
        before=baseline[47:50,103:106,:3].mean(axis=(0,1))
        after=actual[47:50,103:106,:3].mean(axis=(0,1))
        self.assertGreater(before[0],5*before[1])
        self.assertGreater(after[1],3*after[0])
        offset=48*129+104
        self.assertEqual(struct.unpack_from('<I',planes[Channel.INSTANCE_ID],offset*4)[0],7)
        self.assertAlmostEqual(struct.unpack_from('<f',planes[Channel.FORWARD_DEPTH],offset*4)[0],1.,places=5)

    def test_constant_environment_preserves_energy_for_water_and_glass(self):
        for ior in (1.333,1.5):
            with self.subTest(ior=ior):
                original=fixture.slab_scene(self.root/str(ior),ior=ior)
                scene=replace(original,instances=(original.instances[0],))
                _,actual=self.shot(scene,studio=StudioLighting(environment_radiance=1.,panel_strength=0.))
                self.np.testing.assert_allclose(actual[48,64,:3],(1.,1.,1.),rtol=.003,atol=.003)

    def test_dielectric_reflection_sees_object_behind_original_camera(self):
        _,baseline=self.shot(fixture.offscreen_scene(self.root/'base',include_target=False))
        planes,actual=self.shot(fixture.offscreen_scene(self.root/'target'))
        # Pixel (94,48) reflects from (.3,0,-1) to the red target at (.9,0,+1).
        # Aggregate a predeclared interior ROI: individual 16-sample pixels can
        # legitimately contain zero of the ~4% reflected paths.
        delta=(actual[44:53,90:100,:3]-baseline[44:53,90:100,:3]).mean(axis=(0,1))
        self.assertGreater(float(delta[0]),.002)
        self.assertGreater(float(delta[0]),8*max(float(delta[1]),float(delta[2]),1e-5))
        self.assertEqual(struct.unpack_from('<I',planes[Channel.INSTANCE_ID],(48*129+94)*4)[0],7)

    def test_matched_ior_nested_air_cavity_excludes_air_distance_from_water_absorption(self):
        _,without=self.shot(fixture.nested_scene(self.root/'without',include_bubble=False))
        planes,with_air=self.shot(fixture.nested_scene(self.root/'with'))
        # Outer length=1m, air cavity=.5m: water contributes only .5m, even
        # though all absolute IORs equal one. Medium identity still matters.
        self.np.testing.assert_allclose(with_air[48,64,:3]/without[48,64,:3],self.np.array((.25,.5,.8))**(-.5),rtol=.015,atol=.005)
        self.assertEqual(struct.unpack_from('<I',planes[Channel.INSTANCE_ID],(48*129+64)*4)[0],7)

    def test_seeded_underwater_camera_preserves_medium_absorption_and_primary_identity(self):
        pose=Pose((0.,0.,-1.1))
        _,without=self.shot(fixture.nested_scene(self.root/'without',include_bubble=False),camera_pose=pose,camera_media=(7,))
        planes,with_air=self.shot(fixture.nested_scene(self.root/'with'),camera_pose=pose,camera_media=(7,))
        # The camera begins .1m into water. Air removes the same .5m from the
        # remaining .9m camera-to-exit segment; the first visible surface is air.
        self.np.testing.assert_allclose(with_air[48,64,:3]/without[48,64,:3],self.np.array((.25,.5,.8))**(-.5),rtol=.015,atol=.005)
        offset=48*129+64
        self.assertEqual(struct.unpack_from('<I',planes[Channel.INSTANCE_ID],offset*4)[0],8)
        self.assertAlmostEqual(struct.unpack_from('<f',planes[Channel.FORWARD_DEPTH],offset*4)[0],.15,places=5)

    def test_seeded_inside_glass_sixty_degree_ray_totally_internally_reflects(self):
        scene=fixture.tir_scene(self.root)
        pose=Pose(orientation_xyzw=(0.,-math.sin(math.pi/6),0.,math.cos(math.pi/6)))
        planes,actual=self.shot(scene,camera_pose=pose,camera_media=(7,))
        # asin(1/1.5)=41.81 degrees. A 60-degree incident ray reaches (sqrt3,0,-1)
        # then reflects to (2.25*sqrt3,0,+.25), within the green in-medium card.
        center=actual[48,64,:3]
        self.assertGreater(float(center[1]),5*float(center[0]))
        self.assertGreater(float(center[1]),.02)
        offset=48*129+64
        self.assertEqual(struct.unpack_from('<I',planes[Channel.INSTANCE_ID],offset*4)[0],7)
        self.assertAlmostEqual(struct.unpack_from('<f',planes[Channel.FORWARD_DEPTH],offset*4)[0],2.,places=4)

    def test_matched_ior_colored_directional_shadow_excludes_camera_absorption(self):
        # Camera z=-2 is beyond the plate and sees the z=-3 receiver directly.
        # Only the +Z shadow ray crosses the .5m absorbing volume.
        color=(.25,.5,.81)
        light=(DirectionalLight((0.,0.,-1.),(2.,2.,2.)),)
        baseline=replace(fixture.slab_scene(self.root/'base',ior=1.,include_slab=False),lights=light)
        absorbing=replace(fixture.slab_scene(self.root/'absorbing',ior=1.,attenuation_color=color,attenuation_distance=1.),lights=light)
        studio=StudioLighting(environment_radiance=0.,panel_strength=0.)
        pose=Pose((0.,0.,-2.))
        _,base=self.shot(baseline,camera_pose=pose,studio=studio)
        planes,actual=self.shot(absorbing,camera_pose=pose,studio=studio)
        self.assertTrue((base[48,64,:3]>.01).all())
        self.np.testing.assert_allclose(actual[48,64,:3]/base[48,64,:3],self.np.array(color)**.5,rtol=.015,atol=.003)
        self.assertEqual(struct.unpack_from('<I',planes[Channel.INSTANCE_ID],(48*129+64)*4)[0],21)

    def test_wrong_or_missing_camera_seed_rejects_publication_and_invalidates_old_hdr(self):
        for seed,good_pose,bad_pose in (((),Pose(),Pose((0.,0.,-1.25))),
                                        ((7,),Pose((0.,0.,-1.25)),Pose())):
            with self.subTest(seed=seed):
                scene=fixture.slab_scene(self.root/('missing' if not seed else 'wrong'),ior=1.5)
                owner=self.backend(dielectric_camera_media=seed).open_scene(scene)
                try:
                    frame,camera=fixture.exposure(scene,camera_pose=good_pose)
                    owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,tuple(Channel)))
                    self.assertTrue(owner.read_linear_frame()['data'])
                    frame,camera=fixture.exposure(scene,camera_pose=bad_pose,revision=1)
                    with self.assertRaises(RuntimeError):
                        owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,tuple(Channel)))
                    status=owner.diagnostics()['device']['resident_dielectric_info']
                    self.assertGreater(status['fatal_flags'],0)
                    with self.assertRaises((RuntimeError,UnsupportedRequestError)):
                        owner.read_linear_frame()
                    self.receipts.append(dict(seed=list(seed),expected_rejection=True,status=status))
                finally:
                    self.close_owner(owner)

    def test_small_event_budget_records_truncation_without_claiming_convergence(self):
        scene=fixture.nested_scene(self.root)
        self.shot(scene,dielectric_max_events=2)
        status=self.receipts[-1]['diagnostics']['device']['resident_dielectric_info']
        self.assertEqual(status['fatal_flags'],0)
        self.assertGreater(status['event_limit_terminations'],0)
        self.assertEqual(status['max_events'],2)


if __name__=='__main__':unittest.main()
