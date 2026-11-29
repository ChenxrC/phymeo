"""Source contract for private invariant validation, independent of artifacts.

These mechanical gates prove the scope of the factorization; they do not
replace runtime binary64/flag equivalence or transport/quality verification.
"""
import hashlib
from pathlib import Path
import re
import unittest

SHADERS=Path(__file__).parents[1]/'src/phymeo_rendering/backends/_shaders'
PUBLIC_LATENT_LF_SHA256='550ecaa25c1f98da956a0aa639d952adea4a95c68441769ecdde86b27756294e'
ORIGINAL_JVP_LF_SHA256='145842a43e27112f127dd4f6f285614a4690055cbc1a3dd278d1c88b40386ef9'

def function(text,prefix):
    start=text.index(prefix);brace=text.index('{',start);end=brace+1;depth=1
    while depth:
        depth+=(text[end]=='{')-(text[end]=='}');end+=1
    return text[start:end]

def checksum(text):return hashlib.sha256(text.encode('utf-8')).hexdigest()

class MicrofacetGuardHoistContract(unittest.TestCase):
    def setUp(self):
        self.public=(SHADERS/'resident_dielectric_microfacet.glsl').read_text(encoding='utf-8')
        self.guard=(SHADERS/'resident_dielectric_microfacet_guard.glsl').read_text(encoding='utf-8')
        self.jvp=(SHADERS/'resident_dielectric_microfacet_jvp.glsl').read_text(encoding='utf-8')
        self.original=function(self.public,'DmfLatentSample dmfSampleWorldLatent(')
        self.private=function(self.guard,'DmfLatentSample dmfLatentGuardSample(')
    def test_public_latent_helper_remains_exactly_the_declared_original(self):
        self.assertEqual(checksum(self.original),PUBLIC_LATENT_LF_SHA256)
        self.assertNotIn('DmfLatentSample dmfSampleWorldLatent(',self.guard)
    def test_private_primal_map_and_all_field_initialization_are_identical(self):
        suffix=lambda s:s[s.index('    result.supported=true;'):]
        self.assertEqual(suffix(self.original),suffix(self.private))
        initialization=lambda s:s[s.index('    DmfLatentSample result='):s.index('    if(!dmfVector(wo)')]
        self.assertEqual(initialization(self.original),initialization(self.private))
    def test_every_endpoint_keeps_original_wo_finite_unit_and_side_checks(self):
        self.assertIn('if(!dmfVector(wo)||abs(length(wo)-1.0lf)>1e-6lf||wo.z<0.0lf||!fixedValid)return result;',self.private)
        self.assertLess(self.private.index('if(!dmfVector(wo)'),self.private.index('result.supported=true;'))
    def test_fixed_frame_and_optical_guard_expression_order_is_preserved(self):
        expected=self.original[self.original.index('    if(abs(length(frame[0])'):self.original.index('    // Only frame/wo')].replace('return result;','return false;')
        self.assertIn(expected,self.guard)
        expected=self.original[self.original.index('    if(!dmfFinite(r)'):self.original.index('    result.supported=true;')].replace('return result;','return false;')
        self.assertIn(expected,self.guard)
        self.assertIn('if(!dmfVector(frame[0])||!dmfVector(frame[1])||!dmfVector(frame[2]))return false;',self.guard)
    def test_first_actual_endpoint_lazily_caches_only_two_booleans(self):
        j=self.jvp
        self.assertEqual(j.count('bool fixedChecksReady=false,fixedValid=false;'),1)
        self.assertEqual(j.count('if(!fixedChecksReady){fixedValid=dmfLatentGuardFixedInputs(frame,r,ni,nt,u);fixedChecksReady=true;}'),1)
        self.assertLess(j.index('if(local.z<=0.0lf)'),j.index('if(!fixedChecksReady)'))
        self.assertIn('points[side]=dmfLatentGuardSample(frame,local,r,ni,nt,u,true,fixedValid);++result.primalEvaluations;',j)
    def test_original_four_guards_reason_priority_and_primal_count_are_restorable(self):
        j=self.jvp
        j=j.removeprefix('#include "resident_dielectric_microfacet_guard.glsl"\n')
        j=j.replace('        bool fixedChecksReady=false,fixedValid=false;\n','')
        j=j.replace('                if(!fixedChecksReady){fixedValid=dmfLatentGuardFixedInputs(frame,r,ni,nt,u);fixedChecksReady=true;}\n','')
        j=j.replace('points[side]=dmfLatentGuardSample(frame,local,r,ni,nt,u,true,fixedValid);++result.primalEvaluations;',
                    'points[side]=dmfSampleWorldLatent(frame,local,r,ni,nt,u,true);++result.primalEvaluations;')
        self.assertEqual(checksum(j),ORIGINAL_JVP_LF_SHA256)
        self.assertIn('for(uint axis=0u;axis<2u;++axis)',j)
        self.assertIn('for(uint side=0u;side<2u;++side)',j)
    def test_each_jvp_compile_rule_explicitly_tracks_new_include(self):
        cmake=(SHADERS.parent/'_native/CMakeLists.txt').read_text(encoding='utf-8')
        commands=re.findall(r'add_custom_command\(OUTPUT.*?VERBATIM\)',cmake,re.S)
        found=[block for block in commands if 'resident_dielectric_microfacet_jvp.glsl' in block]
        self.assertEqual(len(found),2)
        for command in found:self.assertIn('resident_dielectric_microfacet_guard.glsl',command)
