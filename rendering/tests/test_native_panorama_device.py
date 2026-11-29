"""Actual source-HDR 2D resource, seam/yaw/pole and strict ABI gates."""
import ctypes as ct,hashlib,math,os,unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np
import test_native_full_footprint_device as helpers
from phymeo_rendering.environment import RadianceEnvironment,load_environment,sample_environment
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest,RenderPath
from phymeo_rendering.studio import StudioLighting

@unittest.skipUnless(os.environ.get('PHYMEO_NATIVE_PANORAMA_DLL'),'explicit original HDR GPU slot')
class NativePanoramaDevice(unittest.TestCase):
    def fixture(self):
        h=helpers.NativeFullFootprintDevice(methodName='runTest');self.addCleanup(h.doCleanups)
        base,scene,frame,camera=h.fixture()
        moved=replace(frame,nodes=(replace(frame.nodes[0],world_pose=replace(frame.nodes[0].world_pose,position_m=(0.,0.,4.))),))
        return h,base,scene,moved,camera
    def env(self,base,yaw=0.,constant=False):
        y,x=np.indices((32,64));pixels=np.full((32,64,4),130,np.uint8)
        pixels[...,0]=128 if constant else x*4;pixels[...,1]=128 if constant else y*8;pixels[...,2]=128 if constant else 32
        raw=b'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 32 +X 64\n'+pixels.tobytes()
        p=base.root/'source.hdr';p.write_bytes(raw)
        return RadianceEnvironment(str(p),hashlib.sha256(raw).hexdigest(),face_size=32,yaw_degrees=yaw)
    def open(self,h,base,scene,env):
        lib=Path(os.environ['PHYMEO_NATIVE_PANORAMA_DLL'])
        with patch.dict(os.environ,{'PHYMEO_NATIVE_FOOTPRINT_DLL':str(lib)}):
            return base.open(scene,library_path=lib,shader_directory=lib.parent,dielectric_mode='ggx',dielectric_camera_samples=1,dielectric_samples=1,
                texture_field_samples=64,texture_field_sampling='stratified',studio=StudioLighting(environment_map=env,panel_strength=0.))
    def shoot(self,owner,frame,camera):
        result=owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,tuple(Channel)))
        image=np.frombuffer(owner.read_linear_mean()['data'],'<f4').reshape(camera.height,camera.width,4)
        d=owner.diagnostics()['device'];p=d['resident_environment_footprint_info'];f=d['resident_footprint_info']
        self.assertEqual((p['panorama_abi_version'],p['footprint_shader_abi_version'],p['width'],p['height'],p['mip_levels']),(1,2,64,32,7))
        self.assertEqual((p['wrap_u'],p['wrap_v']),(0,2));self.assertTrue(f['counters_valid']);self.assertEqual(f['environment_representation'],'source-equirectangular-RGBA32F')
        self.assertGreater(f['counts']['environment_calls'],0);self.assertGreaterEqual(f['counts']['environment_taps'],f['counts']['environment_calls'])
        self.assertEqual({p.channel:p.data for p in result.planes}[Channel.VALID],bytes(camera.width*camera.height))
        guides=owner.read_denoising_guides();self.assertEqual((guides['format'],guides['guides_abi_version']),('DIELECTRIC_GUIDES64F32_LE',2))
        g=np.frombuffer(guides['data'],'<f4').reshape(camera.height,camera.width,16)
        np.testing.assert_allclose(g[...,3]+g[...,8:13].sum(axis=-1),1.,atol=2e-5,rtol=0)
        return image,d
    def test_constant_source_HDR_actual_mips_and_sensor_contract(self):
        h,b,scene,frame,camera=self.fixture();env=self.env(b,constant=True);owner=self.open(h,b,scene,env)
        image,d=self.shoot(owner,frame,camera);np.testing.assert_allclose(image[...,:3],2.,rtol=0,atol=3e-5)
        self.assertGreater(d['resident_footprint_info']['max_environment_lod'],0.)
        self.assertEqual(d['resident_environment_footprint_info']['upload_calls'],1)
    def test_source_yaw_and_periodic_seam_match_independent_bilinear_input(self):
        target=np.array((.3,.2,-1.));phi=math.degrees(math.atan2(target[1],target[0]));observed=[]
        h,b,scene,frame,camera=self.fixture()
        camera=replace(camera,width=1,height=1,fx_px=1e6,fy_px=1e6,cx_px=.5-3e5,cy_px=.5+2e5)
        for yaw in (0.,phi+180.-.7,phi+180.+.7):
            env=self.env(b,yaw=yaw)
            image,d=self.shoot(self.open(h,b,scene,env),frame,camera)
            expected=sample_environment(load_environment(env),target[None],yaw_degrees=yaw)[0]
            # GPU bilinear coefficients have finite subtexel precision. At a
            # periodic 3.94 radiance jump, 1/256 weight quantization is <=.0154.
            np.testing.assert_allclose(image[0,0,:3],expected,rtol=0,atol=.016)
            self.assertEqual(d['resident_footprint_info']['counts']['environment_fallbacks'],0)
            observed.append(image[0,0,0])
        self.assertGreater(abs(observed[1]-observed[2]),.5)
    def test_original_cell_pole_overlap_is_explicit_UVmean_fallback(self):
        from phymeo_rendering.panorama_footprint import panorama_environment_mips
        h,b,scene,frame,camera=self.fixture();env=self.env(b)
        camera=replace(camera,width=1,height=1,fx_px=1e6,fy_px=1e6,cx_px=.5,cy_px=.5)
        data=panorama_environment_mips(env);expected=np.frombuffer(data.rgba_f32le[-16:],'<f4')[:3]
        image,d=self.shoot(self.open(h,b,scene,env),frame,camera)
        np.testing.assert_allclose(image[0,0,:3],expected,rtol=0,atol=2e-5)
        self.assertGreater(d['resident_footprint_info']['counts']['environment_fallbacks'],0)
        self.assertEqual(d['resident_footprint_info']['max_environment_lod'],6.)
    def test_old_full_native_rejects_source_panorama_shader_before_device(self):
        old=os.environ.get('PHYMEO_NATIVE_PANORAMA_OLD_DLL')
        if not old:self.skipTest('explicit immutable full-cube native required')
        lib=ct.CDLL(old);lib.pr_error.restype=ct.c_char_p;create=lib.pr_resident_create_ray_query
        create.argtypes=[ct.c_uint32,ct.c_uint32,ct.POINTER(ct.c_uint32),ct.c_size_t,ct.POINTER(ct.c_uint32),ct.c_size_t];create.restype=ct.c_void_p
        folder=Path(os.environ['PHYMEO_NATIVE_PANORAMA_DLL']).parent;programs=[]
        for name in ('resident.vert.spv','resident_rayquery_dielectric_footprint_field_stratified_full_pano.frag.spv'):
            raw=(folder/name).read_bytes();programs.append((ct.c_uint32*(len(raw)//4)).from_buffer_copy(raw))
        self.assertIsNone(create(1,1,programs[0],ct.sizeof(programs[0]),programs[1],ct.sizeof(programs[1])))
        self.assertEqual(lib.pr_error().decode(),'main precision requires status shader layout3 and marker88 together')
        counts=(ct.c_uint64*3)();lib.pr_counts.argtypes=[ct.POINTER(ct.c_uint64)];self.assertEqual(lib.pr_counts(counts),0);self.assertEqual(list(counts),[0,0,0])
    def test_new_native_still_executes_immutable_full_cube_variant(self):
        import phymeo_rendering.backends.native as native
        original=native.RayQueryResidentDevice
        class CubeOnly(original):
            def __init__(self,*a,**kw):kw['panorama_footprint']=False;super().__init__(*a,**kw)
        old=os.environ.get('PHYMEO_NATIVE_PANORAMA_OLD_DLL')
        if not old:self.skipTest('explicit immutable full-cube shader required')
        h,b,scene,frame,camera=self.fixture();lib=Path(os.environ['PHYMEO_NATIVE_PANORAMA_DLL']);env=self.env(b,constant=True)
        with patch.object(native,'RayQueryResidentDevice',CubeOnly),patch.dict(os.environ,{'PHYMEO_NATIVE_FOOTPRINT_DLL':str(lib)}):
            owner=b.open(scene,library_path=lib,shader_directory=Path(old).parent,texture_field_sampling='stratified',dielectric_camera_samples=1,dielectric_samples=1,
                studio=StudioLighting(environment_map=env,panel_strength=0.))
        owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,(Channel.RGB,)))
        self.assertEqual(owner.diagnostics()['device']['resident_footprint_info']['footprint_shader_abi_version'],1)
        value=owner.read_linear_mean();self.assertEqual(value['batches'],1)
        np.testing.assert_allclose(np.frombuffer(value['data'],'<f4').reshape(camera.height,camera.width,4)[...,:3],2.,atol=3e-5,rtol=0)
        resource=owner.diagnostics()['device']['resident_environment_footprint_info']
        self.assertEqual((resource['loaded'],resource['side'],resource['pixel_environment_abi_version']),(1,32,1))
