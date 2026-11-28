"""Opt-in real GPU single-frame HDR checks before exposure and tone mapping."""
from dataclasses import replace
import hashlib,math,os,struct
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from phymeo_rendering.assets import TextureMap,TexturedMaterial
from phymeo_rendering.backends import BackendUnavailableError,UnsupportedRequestError
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.outputs import Channel
from phymeo_rendering.studio import StudioLighting
import test_native_indirect_device as fixture


@unittest.skipUnless(os.environ.get('PHYMEO_NATIVE_LINEAR_DLL'),'explicit single-frame HDR GPU slot')
class LinearDevice(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.helper=fixture.IndirectDevice()
        self.scene=self.helper.fixture(self.root)
        self.owners=[];self.addCleanup(self.close_all)

    def open(self,scene=None,**extra):
        path=Path(os.environ['PHYMEO_NATIVE_LINEAR_DLL'])
        args=dict(library_path=path,shader_directory=path.parent,resident=True,
                  linear_output=True,validation=True,
                  device_index=int(os.environ.get('PHYMEO_NATIVE_DEVICE_INDEX','1')))
        args.update(extra)
        owner=NativeBackend(**args).open_scene(scene or self.scene)
        self.owners.append(owner);return owner

    def close_all(self):
        for owner in reversed(self.owners):
            owner.close();info=owner.diagnostics()['device'];t=info['resident_telemetry']
            self.assertEqual(info['validation_errors'],0)
            self.assertEqual(info['validation_warnings'],0)
            self.assertEqual(t['device_local_bytes_current'],0)
            self.assertEqual(t['host_visible_bytes_current'],0)
            self.assertEqual(t['allocation_count'],t['free_count'])
        if self.owners:
            info=self.owners[0].diagnostics()['device']
            for name in ('live_contexts','live_frames','live_resources'):self.assertEqual(info[name],0)

    def shot(self,owner,index=0,channels=tuple(Channel),extent=None):
        frame,camera=self.helper.frame(index)
        if extent:camera=replace(camera,width=extent[0],height=extent[1])
        return self.helper.shot(owner,frame,camera,channels)

    def raw(self,owner):
        value=owner.read_linear_frame()
        self.assertEqual(value['format'],'RGBA32F_LE')
        self.assertEqual(value['space'],'scene-linear-before-exposure')
        self.assertEqual(value['primary_visibility_samples'],1)
        pixels=tuple(struct.iter_unpack('<4f',value['data']))
        self.assertTrue(all(math.isfinite(c) and c>=0 for pixel in pixels for c in pixel))
        self.assertTrue(all(pixel[3]==1. for pixel in pixels))
        return value,pixels

    def test_hdr_exposure_display_once_and_legacy_sensors(self):
        scene=replace(self.scene,lights=())
        studio=StudioLighting(environment_radiance=4.,panel_strength=0.)
        raws=[];rgbs=[]
        for exposure in (.125,1.,8.):
            owner=self.open(scene,studio=studio,exposure=exposure)
            before=self.shot(owner);value,pixels=self.raw(owner)
            self.assertGreater(max(pixel[0] for pixel in pixels),1.)
            self.assertEqual(value['frame_key']['tick'],0)
            raws.append(value['data']);rgbs.append(before[Channel.RGB])
            for pixel in range(64*64):
                for c in range(3):
                    x=min(1.,max(0.,pixels[pixel][c]*exposure))
                    y=12.92*x if x<=.0031308 else 1.055*x**(1/2.4)-.055
                    self.assertLessEqual(abs(round(y*255)-before[Channel.RGB][3*pixel+c]),1)
            legacy=self.open(scene,studio=studio,exposure=exposure,linear_output=False)
            old=self.shot(legacy)
            for channel in fixture.SENSORS:self.assertEqual(old[channel],before[channel])
            self.assertLessEqual(max(abs(a-b) for a,b in zip(old[Channel.RGB],before[Channel.RGB])),1)
        self.assertEqual(raws[0],raws[1]);self.assertEqual(raws[1],raws[2])
        self.assertNotEqual(rgbs[0],rgbs[1])

    def test_repeated_rgb_sensors_and_failure_do_not_mix_frames(self):
        owner=self.open(studio=StudioLighting(environment_radiance=2.,panel_strength=0.))
        with self.assertRaises(UnsupportedRequestError):owner.read_linear_frame()
        first=self.shot(owner);raw=self.raw(owner)[0]
        self.assertEqual(self.shot(owner,index=1),first)
        self.assertEqual(self.raw(owner)[0]['data'],raw['data'])
        self.assertEqual(self.raw(owner)[0]['frame_key']['tick'],1)
        self.shot(owner,index=2,channels=fixture.SENSORS,extent=(63,47))
        self.assertEqual(self.raw(owner)[0]['data'],raw['data'])
        self.assertEqual(self.raw(owner)[0]['frame_key']['tick'],1)
        with self.assertRaises(UnsupportedRequestError):owner.read_linear_mean()
        with self.assertRaises(UnsupportedRequestError):owner.reset_accumulation()
        with patch('phymeo_rendering.backends.native.Capture',side_effect=ValueError('rejected publication')):
            with self.assertRaisesRegex(ValueError,'rejected publication'):self.shot(owner,index=3)
        with self.assertRaises(UnsupportedRequestError):owner.read_linear_frame()
        self.assertEqual(self.shot(owner,index=4),first)
        self.assertEqual(self.raw(owner)[0]['frame_key']['tick'],4)
        info=owner.diagnostics()
        self.assertIsNone(info['progressive'])
        self.assertFalse(info['linear_output']['accumulation'])
        from phymeo_rendering.scene import DirectionalLight
        lights=(DirectionalLight((0.,0.,-1.),(4.,2.,1.)),)
        owner.set_directional_lights(lights)
        changed=self.shot(owner,index=5)
        fresh=self.open(replace(self.scene,lights=lights),studio=StudioLighting(environment_radiance=2.,panel_strength=0.))
        self.assertEqual(changed,self.shot(fresh,index=5))
        self.assertNotEqual(self.raw(owner)[0]['data'],raw['data'])
        self.assertEqual(self.raw(owner)[0]['data'],self.raw(fresh)[0]['data'])
        native=info['device']['resident_progressive_info']
        self.assertEqual((native['bounces'],native['samples_per_batch'],native['max_batches'],native['batches']),(0,1,1,1))

    def test_normal_and_area_grid_and_neutral_display(self):
        from PIL import Image
        path=self.root/'normal.png';Image.frombytes('RGB',(1,1),bytes((128,128,255))).save(path)
        normal=TextureMap(str(path),hashlib.sha256(path.read_bytes()).hexdigest())
        scene=replace(self.scene,materials=(TexturedMaterial('white',(.7,)*3,0.,1.,normal_map=normal),*self.scene.materials[1:]))
        for grid in (2,4,8):
            for transform in ('clip','pbr-neutral'):
                owner=self.open(scene,area_light_grid=grid,display_transform=transform,studio=StudioLighting(panel_strength=2.))
                image=self.shot(owner);self.raw(owner)
                legacy=self.open(scene,linear_output=False,area_light_grid=grid,display_transform=transform,studio=StudioLighting(panel_strength=2.))
                old=self.shot(legacy)
                for channel in fixture.SENSORS:self.assertEqual(image[channel],old[channel])
                self.assertLessEqual(max(abs(a-b) for a,b in zip(image[Channel.RGB],old[Channel.RGB])),1)

    def test_directional_hdr_sky_and_resize(self):
        from phymeo_rendering.environment import RadianceEnvironment
        path=self.root/'direction.hdr'
        row=bytes((128,16,0,132))*4+bytes((0,16,128,132))*4
        data=b'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 8\n'+row*4
        path.write_bytes(data)
        environment=RadianceEnvironment(str(path),hashlib.sha256(data).hexdigest(),face_size=16)
        owner=self.open(studio=StudioLighting(panel_strength=0.,environment_map=environment))
        self.shot(owner);raw,pixels=self.raw(owner)
        self.assertGreater(max(c for pixel in pixels for c in pixel[:3]),1.)
        self.shot(owner,index=1,extent=(47,35))
        value,pixels=self.raw(owner)
        self.assertEqual((value['width'],value['height']),(47,35))
        self.assertEqual(len(pixels),47*35)

if __name__=='__main__':unittest.main()
