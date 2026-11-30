"""Explicit real GPU functional gates for the opt-in semantic atlas path.

These tiny deterministic fixtures validate resource/linear semantics and strict
API compatibility. They are not the predeclared B3A quality comparisons.
"""
from dataclasses import replace
import hashlib
import importlib.util
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
import base64
import ctypes as ct
import json

from phymeo_rendering.assets import Mesh, TextureMap, TexturedMaterial
from phymeo_rendering.backends import BackendUnavailableError
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.cameras import Camera
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest, RenderPath
from phymeo_rendering.scene import FrameKey, Instance, NodePose, Pose, SceneFrame, VisualScene
from phymeo_rendering.studio import StudioLighting


@unittest.skipUnless(os.environ.get('PHYMEO_NATIVE_FOOTPRINT_DLL'), 'explicit footprint GPU slot')
class NativeFootprintDevice(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np=np;self.temp=TemporaryDirectory(prefix='phymeo-footprint-');self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.owners=[];self.addCleanup(self.close_all)

    def close_all(self):
        for owner in reversed(self.owners):
            owner.close();info=owner.diagnostics()['device']
            self.assertEqual(info['validation_errors'],0);self.assertEqual(info['validation_warnings'],0)
            t=info['resident_telemetry'];self.assertEqual(t['allocation_count'],t['free_count'])
            self.assertEqual(t['device_local_bytes_current'],0)
        if self.owners:
            for key in ('live_contexts','live_frames','live_resources'):
                self.assertEqual(self.owners[-1].diagnostics()['device'][key],0)

    def scene(self, *, normals=False):
        from PIL import Image
        path=self.root/'quad.gltf';scale=512.
        positions=((-10,10,-2),(10,10,-2),(10,-10,-2),(-10,-10,-2))
        uv=((0,0),(scale,0),(scale,scale),(0,scale))
        raw=struct.pack('<12f',*(v for p in positions for v in p))+struct.pack('<12f',*((0,0,1)*4))
        raw+=struct.pack('<8f',*(v for p in uv for v in p))+struct.pack('<6H',0,2,1,0,3,2)
        data=dict(asset={'version':'2.0'},scene=0,scenes=[{'nodes':[0]}],nodes=[{'mesh':0}],
            meshes=[{'primitives':[{'attributes':{'POSITION':0,'NORMAL':1,'TEXCOORD_0':2},'indices':3}]}],
            buffers=[{'byteLength':len(raw),'uri':'data:application/octet-stream;base64,'+base64.b64encode(raw).decode()}],
            bufferViews=[{'buffer':0,'byteOffset':o,'byteLength':n} for o,n in ((0,48),(48,48),(96,32),(128,12))],
            accessors=[{'bufferView':i,'componentType':5126,'count':4,'type':k} for i,k in enumerate(('VEC3','VEC3','VEC2'))]+
                      [{'bufferView':3,'componentType':5123,'count':6,'type':'SCALAR'}])
        data['accessors'][0].update(min=[-10,-10,-2],max=[10,10,-2])
        path.write_text(json.dumps(data),encoding='utf-8')
        image=self.root/'checker.png';Image.frombytes('RGB',(2,2),bytes((0,0,0,255,255,255,255,255,255,0,0,0))).save(image)
        normal=None
        if normals:
            n=self.root/'normal.png';Image.frombytes('RGB',(3,5),bytes((128,128,255))*15).save(n)
            normal=TextureMap(str(n),hashlib.sha256(n.read_bytes()).hexdigest())
        material=TexturedMaterial('paint',(1,1,1),0,1,TextureMap(str(image),hashlib.sha256(image.read_bytes()).hexdigest()),normal_map=normal)
        scene=VisualScene('footprint-functional',(Mesh('quad',str(path)),),(material,),(Instance(7,'quad','paint','quad'),))
        key=FrameKey(scene.key,'world',0,0,0,'authored');frame=SceneFrame(key,0,(NodePose('quad',Pose()),))
        camera=Camera('front',key,Pose(),32,24,8,8,16,12,.1,10)
        return scene,frame,camera

    def open(self,scene,**kwargs):
        lib=Path(os.environ['PHYMEO_NATIVE_FOOTPRINT_DLL'])
        config=dict(library_path=lib,shader_directory=lib.parent,device_index=int(os.environ.get('PHYMEO_NATIVE_FOOTPRINT_DEVICE_INDEX','1')),
            resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='smooth',
            dielectric_camera_samples=4,dielectric_samples=4,dielectric_max_events=16,dielectric_accumulation=True,
            dielectric_guides=True,texture_filtering='footprint',validation=True,
            studio=StudioLighting(environment_radiance=1,panel_strength=0))
        config.update(kwargs);owner=NativeBackend(**config).open_scene(scene);self.owners.append(owner);return owner

    def test_semantic_linear_mip_mean_and_independent_pixel_center_sensors(self):
        scene,frame,camera=self.scene();owner=self.open(scene)
        result=owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,tuple(Channel)))
        guides=owner.read_denoising_guides(accumulated=False)
        a=self.np.frombuffer(guides['data'],'<f4').reshape(24,32,12)
        self.np.testing.assert_allclose(a[:,:,:3],.5,rtol=0,atol=3e-6)
        self.np.testing.assert_allclose(a[:,:,3],1,rtol=0,atol=1e-6)
        planes={p.channel:p.data for p in result.planes}
        self.assertEqual(set(struct.unpack('<768I',planes[Channel.INSTANCE_ID])),{7})
        self.np.testing.assert_allclose(self.np.frombuffer(planes[Channel.FORWARD_DEPTH],'<f4'),2,atol=1e-5,rtol=0)
        info=owner.diagnostics()['device']['resident_filtering_info']
        self.assertEqual((info['supported'],info['enabled'],info['color_loaded']),(1,1,1))
        self.assertGreater(info['mip_records'],1)
        # Same owner independent batch, linear mean remains the exact semantic constant.
        owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,(Channel.RGB,)))
        self.assertEqual(owner.read_linear_mean()['batches'],2)

    def test_npot_normal_mean_is_world_normal_not_srgb_color(self):
        scene,frame,camera=self.scene(normals=True);owner=self.open(scene)
        owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,(Channel.RGB,)))
        read=owner.read_denoising_guides(accumulated=False);a=self.np.frombuffer(read['data'],'<f4').reshape(24,32,12)
        n=self.np.array((1/255,-1/255,1.));n/=self.np.linalg.norm(n)
        self.np.testing.assert_allclose(a[:,:,4:7],self.np.broadcast_to(n,(24,32,3)),rtol=0,atol=3e-6)
        info=owner.diagnostics()['device']['resident_filtering_info'];self.assertEqual(info['normal_loaded'],1)

    def test_tiny_nonzero_eigenvector_does_not_underflow_to_nan(self):
        scene,frame,camera=self.scene()
        path=self.root/'quad.gltf';doc=json.loads(path.read_text());raw=bytearray(base64.b64decode(doc['buffers'][0]['uri'].split(',')[1]))
        struct.pack_into('<8f',raw,96,0,0,1e-30,512,1e-30,1024,0,512)
        doc['buffers'][0]['uri']='data:application/octet-stream;base64,'+base64.b64encode(raw).decode();path.write_text(json.dumps(doc))
        owner=self.open(scene);owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,(Channel.RGB,)))
        g=owner.read_denoising_guides(accumulated=False)
        values=self.np.frombuffer(g['data'],'<f4').reshape(24,32,12)
        self.assertTrue(self.np.isfinite(values).all());self.np.testing.assert_allclose(values[:,:,3],1,rtol=0,atol=1e-6)

    def test_invalid_periodic_guard_rejected_before_publication_and_valid_retry(self):
        from phymeo_rendering.assets import Material
        from phymeo_rendering.backends._native_filtering import filtered_upload,set_filtered_maps
        from phymeo_rendering.backends._native_texture import pack_textures
        scene,frame,camera=self.scene();plain=replace(scene,materials=(Material('paint',(1,1,1),0,1),))
        owner=self.open(plain);device=owner._delegate.device
        raw=pack_textures(scene,owner._delegate.meshes,device.info());abi=device.info()['resident_filtering_info']['filtering_abi_version']
        field=16 if abi>=2 else None
        sampling='stratified' if abi==3 else 'gauss'
        bad=filtered_upload(raw,field_samples=field,field_sampling=sampling);bad.rgba[0]=.25
        with self.assertRaisesRegex(RuntimeError,'periodic guard'):
            set_filtered_maps(device,bad)
        self.assertEqual(device.info()['resident_filtering_info']['upload_calls'],0)
        set_filtered_maps(device,filtered_upload(raw,field_samples=field,field_sampling=sampling))
        owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,(Channel.RGB,)))
        self.assertEqual(device.info()['resident_filtering_info']['upload_calls'],1)

    def test_old_dll_rejects_new_shader_layout_before_device_creation(self):
        old=os.environ.get('PHYMEO_NATIVE_FOOTPRINT_OLD_DLL')
        if not old:self.skipTest('explicit immutable B2 library required for compatibility gate')
        # Enter the OLD native Context directly: a missing optional Python
        # setter or unrelated fixture error cannot satisfy this gate.
        lib=ct.CDLL(str(old));create=lib.pr_resident_create_ray_query
        create.argtypes=[ct.c_uint32,ct.c_uint32,ct.POINTER(ct.c_uint32),ct.c_size_t,ct.POINTER(ct.c_uint32),ct.c_size_t]
        create.restype=ct.c_void_p;lib.pr_error.restype=ct.c_char_p
        folder=Path(os.environ['PHYMEO_NATIVE_FOOTPRINT_DLL']).parent
        programs=[]
        for name in ('resident.vert.spv','resident_rayquery_dielectric_footprint.frag.spv'):
            raw=(folder/name).read_bytes();programs.append((ct.c_uint32*(len(raw)//4)).from_buffer_copy(raw))
        handle=create(1,1,programs[0],ct.sizeof(programs[0]),programs[1],ct.sizeof(programs[1]))
        self.assertIsNone(handle)
        self.assertEqual(lib.pr_error().decode(),'main precision requires status shader layout3 and marker88 together')
        counts=(ct.c_uint64*3)();lib.pr_counts.argtypes=[ct.POINTER(ct.c_uint64)]
        self.assertEqual(lib.pr_counts(counts),0);self.assertEqual(list(counts),[0,0,0])


if __name__=='__main__':unittest.main()
