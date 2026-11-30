"""Versioned joint-field upload/selection contracts, no device construction."""
import ctypes as ct, unittest
from phymeo_rendering.backends import UnsupportedRequestError
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.backends._native_resident import ResidentDevice
from phymeo_rendering.backends._native_filtering import filtered_upload
from test_native_filtering import source

class NativeFieldHostTests(unittest.TestCase):
    def test_new_semantics_have_separate_version_and_raw_encoded_r(self):
        p=filtered_upload(source(True),field_samples=16)
        self.assertEqual((p.config.abi_version,p.config.reserved),(2,16))
        self.assertEqual(p.records[0].mip_count,65536+2)
        at=(p.mips[0].y*p.config.array_width+p.mips[0].x)*4
        self.assertAlmostEqual(p.rgba[at+3],1/255,delta=1e-9)
        self.assertEqual(p.diagnostics['field_samples'],16)
        self.assertIn('raw',p.diagnostics['roughness'])

    def test_field_has_explicit_4_16_64_budgets_and_rejects_ambiguous_inputs(self):
        for k in (4,16,64):self.assertEqual(filtered_upload(source(),field_samples=k).config.reserved,k)
        for invalid in (True,0,1,8,16.,256):
            with self.assertRaises(UnsupportedRequestError):filtered_upload(source(),field_samples=invalid)
            with self.assertRaises(UnsupportedRequestError):NativeBackend(texture_field_samples=invalid)

    def test_stratified_has_separate_semantic_shader_and_upload_version(self):
        p=filtered_upload(source(True),field_samples=16,field_sampling='stratified')
        self.assertEqual(p.config.abi_version,3)
        self.assertEqual(p.diagnostics['field_sampling'],'stratified')
        self.assertEqual(NativeBackend().texture_field_sampling,'stratified')
        for invalid in ('random','',None):
            with self.assertRaises(UnsupportedRequestError):NativeBackend(texture_field_sampling=invalid)
            with self.assertRaises(UnsupportedRequestError):filtered_upload(source(),field_samples=16,field_sampling=invalid)

    def test_field_normal_keeps_raw_decode_before_bilinear_normalization(self):
        p=filtered_upload(source(),normals=True,field_samples=4)
        self.assertEqual(p.config.kind,1);self.assertIn('raw_normal_field_v2',p.diagnostics['semantic'])
        at=(p.mips[0].y*p.config.array_width+p.mips[0].x)*4
        self.assertEqual(tuple(p.rgba[at:at+4]),(-1,-1,-1,1))

    def test_new_shader_filename_is_separate_from_legacy_footprint(self):
        d=object.__new__(ResidentDevice)
        d._shader_prefix='resident_rayquery';d._area_light_grid=2;d._normal_maps_requested=True
        d._dielectric_requested=True;d._microfacet_requested=False;d._footprint_requested=True
        d._field_filtering_requested=True;d._field_sampling_requested='gauss'
        self.assertEqual(d._shader_filename('frag'),'resident_rayquery_normal_dielectric_footprint_field.frag.spv')
        d._field_sampling_requested='stratified'
        self.assertEqual(d._shader_filename('frag'),'resident_rayquery_normal_dielectric_footprint_field_stratified.frag.spv')
        d._field_filtering_requested=False
        self.assertEqual(d._shader_filename('frag'),'resident_rayquery_normal_dielectric_footprint.frag.spv')

if __name__=='__main__':unittest.main()
