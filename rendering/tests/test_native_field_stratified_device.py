"""Actual Gauss-v2 compatibility and predevice v3-mismatch rejection."""
import ctypes as ct,os,struct,unittest
from pathlib import Path
from phymeo_rendering.backends import BackendUnavailableError
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest,RenderPath
import test_native_filtering_device as helper_module

@unittest.skipUnless(os.environ.get('PHYMEO_NATIVE_FIELD_STRATIFIED_DLL'),'explicit field GPU slot')
class NativeStratifiedCompatibility(unittest.TestCase):
    def test_new_native_runs_immutable_gauss_shader_with_explicit_gauss_request(self):
        helper=helper_module.NativeFootprintDevice(methodName='runTest');helper.setUp();self.addCleanup(helper.doCleanups)
        scene,frame,camera=helper.scene(normals=True)
        current=Path(os.environ['PHYMEO_NATIVE_FIELD_STRATIFIED_DLL'])
        old=Path(os.environ['PHYMEO_NATIVE_FIELD_GAUSS_DLL'])
        owner=helper.open(scene,library_path=current,shader_directory=old.parent,texture_field_sampling='gauss')
        owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,(Channel.RGB,)))
        info=owner.diagnostics()['device']['resident_filtering_info']
        self.assertEqual((info['filtering_abi_version'],info['field_samples'],info['field_sampling']),(2,16,'deterministic-gauss'))
        self.assertEqual(owner.read_linear_mean()['batches'],1)
        self.assertEqual(owner.read_denoising_guides()['rgb_history_batches'],1)

    def test_old_field_native_rejects_stratified_shader_before_vulkan_creation(self):
        old=ct.CDLL(os.environ['PHYMEO_NATIVE_FIELD_GAUSS_DLL']);old.pr_error.restype=ct.c_char_p
        create=old.pr_resident_create_ray_query
        create.argtypes=[ct.c_uint32,ct.c_uint32,ct.POINTER(ct.c_uint32),ct.c_size_t,ct.POINTER(ct.c_uint32),ct.c_size_t];create.restype=ct.c_void_p
        folder=Path(os.environ['PHYMEO_NATIVE_FIELD_STRATIFIED_DLL']).parent;programs=[]
        for name in ('resident.vert.spv','resident_rayquery_dielectric_footprint_field_stratified.frag.spv'):
            raw=(folder/name).read_bytes();programs.append((ct.c_uint32*(len(raw)//4)).from_buffer_copy(raw))
        handle=create(1,1,programs[0],ct.sizeof(programs[0]),programs[1],ct.sizeof(programs[1]))
        self.assertIsNone(handle)
        self.assertEqual(old.pr_error().decode(),'footprint shader ABI5 requires marker89')
        counts=(ct.c_uint64*3)();old.pr_counts.argtypes=[ct.POINTER(ct.c_uint64)]
        self.assertEqual(old.pr_counts(counts),0);self.assertEqual(list(counts),[0,0,0])

if __name__=='__main__':unittest.main()
