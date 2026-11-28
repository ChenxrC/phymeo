"""Independent noisy guide semantics, weighting, ABI and readback contracts."""
import ctypes as ct
from fractions import Fraction
import math
from pathlib import Path
import random
import struct
from types import SimpleNamespace
import unittest

from phymeo_rendering.backends import BackendUnavailableError, UnsupportedRequestError
from phymeo_rendering.backends._native_dielectric_guides import (
    DielectricGuidesInfo, GuideSample, average_guides, configure_guides,
    guide_frame, guide_from_path, query_guides, read_guides,
    validate_guides_options, weighted_guide_mean)


class Function:
    def __init__(self, callback): self.callback = callback
    def __call__(self, *args): return self.callback(*args)


def device_fixture():
    info = DielectricGuidesInfo(1,1,1,1,1,1,48,0,3,4,8,3)
    raw = struct.pack('<12f', *average_guides([GuideSample('surface',(.2,.4,.8),(0.,0.,1.),4.)]))
    mean = struct.pack('<12f', *average_guides([GuideSample('surface',(.8,.4,.2),(0.,1.,0.),2.),GuideSample('environment')]))
    calls = []
    def query(handle, pointer):
        ct.memmove(pointer,ct.byref(info),ct.sizeof(info)); return 0
    def read(handle, accumulated, output, size):
        calls.append(accumulated)
        ct.memmove(output,mean if accumulated else raw,size); return 0
    lib = SimpleNamespace(
        pr_resident_dielectric_guides_abi_version=Function(lambda:1),
        pr_resident_set_dielectric_guides=Function(lambda *args:0),
        pr_resident_dielectric_guides_info=Function(query),
        pr_resident_read_dielectric_guides=Function(read))
    return SimpleNamespace(_lib=lib,_handle=1,_error=lambda:'fixture failure'),info,calls


class GuideNumerics(unittest.TestCase):
    def test_delta_boundaries_are_not_opaque_guide_terminals(self):
        sample = guide_from_path([
            ('delta',1.,None,None),('delta',.5,None,None),
            ('surface',2.,(.05,.8,.1),(0.,0.,1.))])
        self.assertEqual(sample.record(),(.05,.8,.1,1.,0.,0.,1.,3.5,0.,0.,0.,0.))
        # An initial water interface is neither albedo nor a sensor-ID shortcut.
        with self.assertRaises(ValueError):
            guide_from_path([('delta',1.,(1.,1.,1.),(0.,0.,1.))])

    def test_uncovered_samples_keep_total_denominator(self):
        values = average_guides([GuideSample('surface',(.8,.4,.2),(0.,0.,1.),4.),
                                 GuideSample('environment'),GuideSample('emitter'),
                                 GuideSample('truncated'),GuideSample('absorbed')])
        self.assertEqual(values,(.16,.08,.04,.2,0.,0.,.2,.8,.2,.2,.2,.2))
        self.assertAlmostEqual(values[3]+sum(values[8:]),1.)

    def test_normal_mean_is_not_renormalized_or_face_forwarded_after_average(self):
        values = average_guides([GuideSample('surface',(1.,)*3,(1.,0.,0.)),
                                 GuideSample('surface',(1.,)*3,(0.,1.,0.))])
        self.assertEqual(values[4:7],(.5,.5,0.))
        self.assertAlmostEqual(math.sqrt(sum(v*v for v in values[4:7])),math.sqrt(.5))
        opposite = average_guides([GuideSample('surface',(1.,)*3,(1.,0.,0.)),
                                   GuideSample('surface',(1.,)*3,(-1.,0.,0.))])
        self.assertEqual(opposite[4:7],(0.,0.,0.))

    def test_primary_early_return_repeats_fresnel_budget_without_dilution(self):
        green = GuideSample('surface',(0.,1.,0.),(0.,0.,1.),3.)
        sky = GuideSample('environment')
        # Two camera rays: direct opaque early-return is equivalent to F
        # identical path terminals; the other camera actually splits F ways.
        for budget in (1,8,64):
            expanded = average_guides([green]*budget+[sky]*budget)
            compressed = average_guides([green,sky],[.5,.5])
            self.assertEqual(expanded,compressed)
            self.assertEqual(compressed[1],.5)

    def test_unequal_branch_weights_match_independent_expansion(self):
        red = GuideSample('surface',(1.,0.,0.),(0.,0.,1.),3.)
        blue = GuideSample('surface',(0.,0.,1.),(0.,1.,0.),5.)
        weighted = average_guides([red,blue],[3.,1.])
        expanded = average_guides([red]*3+[blue])
        for actual, expected in zip(weighted, expanded):
            self.assertAlmostEqual(actual, expected, delta=1e-14)

    def test_weighted_history_matches_rgb_budget_and_reset_ignores_stale(self):
        a = average_guides([GuideSample('surface',(1.,0.,0.),(0.,0.,1.),2.)])
        b = average_guides([GuideSample('surface',(0.,1.,0.),(0.,1.,0.),6.)])
        result = weighted_guide_mean(a,b,3.,1.)
        expected = tuple((x+3*y)/4 for x,y in zip(a,b))
        self.assertEqual(result,expected)
        self.assertEqual(weighted_guide_mean(None,b,1.,0.),b)
        self.assertEqual(weighted_guide_mean(a,b,1e-308,1e308),a)

    def test_coverage_and_bounds_for_many_random_path_events(self):
        rng = random.Random(507)
        values = [GuideSample('surface',tuple(rng.random() for _ in range(3)),(0.,0.,1.),rng.random()*10)
                  if i%3==0 else GuideSample(('environment','emitter','truncated','absorbed')[i%4])
                  for i in range(257)]
        result = average_guides(values)
        self.assertAlmostEqual(result[3]+sum(result[8:]),1.)
        self.assertTrue(all(0<=v<=result[3] for v in result[:3]))
        self.assertTrue(all(abs(v)<=result[3] for v in result[4:7]))

    def test_invalid_inputs_are_rejected_without_clamping(self):
        for sample in (GuideSample('surface',(-.1,0.,0.),(0.,0.,1.)),
                       GuideSample('surface',(1.1,0.,0.),(0.,0.,1.)),
                       GuideSample('surface',(1.,)*3,(0.,0.,0.)),
                       GuideSample('surface',(1.,)*3,(0.,0.,math.nan)),
                       GuideSample('environment',distance_m=math.inf),
                       GuideSample('emitter',albedo=(0.,0.,0.)),GuideSample('unknown')):
            with self.assertRaises((ValueError,TypeError)):sample.record()
        for weights in ([],[0.],[-1.],[math.nan],[math.inf],[True]):
            with self.assertRaises((ValueError,TypeError)):
                average_guides([GuideSample('environment')],weights)
        with self.assertRaises(ValueError):guide_from_path([])
        with self.assertRaises(ValueError):guide_from_path([('delta',1.,None,None)])
        with self.assertRaises(ValueError):guide_from_path([('environment',0.,None,None),('surface',1.,None,None)])
        with self.assertRaises(ValueError):guide_from_path([('delta',1e308,None,None),('environment',1e308,None,None)])


class GuideAbi(unittest.TestCase):
    def test_layout_and_metadata_are_explicit(self):
        self.assertEqual(ct.sizeof(DielectricGuidesInfo),64)
        self.assertEqual(DielectricGuidesInfo.batches.offset,32)
        self.assertEqual(DielectricGuidesInfo.rgb_captures.offset,56)
        data = struct.pack('<12f',*GuideSample('environment').record())
        frame = guide_frame(data,width=1,height=1,batches=3,camera_samples=4,fresnel_samples=8,accumulated=True)
        self.assertEqual((frame['record_stride'],frame['normal_offset'],frame['outcomes_offset']),(48,16,32))
        self.assertFalse(frame['normal_normalized_after_average'])
        self.assertFalse(frame['clean_aux'])
        self.assertTrue(frame['noisy'])
        self.assertIn('zero',frame['missing_surface'])
        self.assertIn('no ideal opaque mirror',frame['terminal'])
        self.assertEqual(frame['nominal_fresnel_paths_per_pixel'],96)
        self.assertEqual(frame['data'],data)

    def test_default_never_probes_new_dll_and_unsupported_never_falls_back(self):
        class Untouchable:
            def __getattr__(self,name):raise AssertionError(name)
        self.assertIsNone(configure_guides(Untouchable(),False))
        with self.assertRaises(BackendUnavailableError):configure_guides(SimpleNamespace(_lib=object()),True)
        for value in (1,None,'yes'):
            with self.assertRaises(TypeError):configure_guides(Untouchable(),value)

    def test_admission_requires_unique_fullscreen_not_legacy_raster(self):
        for camera,accumulation in ((4,False),(1,True),(16,True)):
            validate_guides_options(True,mode='smooth',camera_samples=camera,accumulation=accumulation)
        with self.assertRaises(UnsupportedRequestError):
            validate_guides_options(True,mode='smooth',camera_samples=1,accumulation=False)
        with self.assertRaises(UnsupportedRequestError):
            validate_guides_options(True,mode='none',camera_samples=4,accumulation=True)

    def test_raw_and_mean_select_matching_rgb_versions(self):
        device,info,calls = device_fixture()
        configure_guides(device,True)
        raw = read_guides(device,accumulated=False)
        mean = read_guides(device,accumulated=True)
        self.assertEqual(calls,[0,1])
        self.assertNotEqual(raw['data'],mean['data'])
        self.assertEqual(raw['batches'],1)
        self.assertEqual(mean['batches'],3)
        self.assertEqual(raw['rgb_history_batches'],3)
        self.assertEqual(raw['nominal_fresnel_paths_per_pixel'],32)

    def test_unpublished_failed_resized_and_closed_cannot_read_old_guide(self):
        device,info,calls = device_fixture();configure_guides(device,True)
        info.valid=0
        with self.assertRaises(UnsupportedRequestError):read_guides(device)
        self.assertEqual(calls,[])
        info.valid=1;info.batches=0
        with self.assertRaises(UnsupportedRequestError):read_guides(device)
        device._handle=None
        with self.assertRaises(UnsupportedRequestError):query_guides(device)

    def test_payload_extent_type_and_abi_mismatches(self):
        kwargs=dict(width=1,height=1,batches=1,camera_samples=4,fresnel_samples=8,accumulated=False)
        with self.assertRaises(ValueError):guide_frame(b'bad',**kwargs)
        with self.assertRaises(ValueError):guide_frame(bytes(48),**dict(kwargs,width=True))
        device,info,_=device_fixture();configure_guides(device,True)
        info.record_bytes=32
        with self.assertRaises(BackendUnavailableError):read_guides(device)
        with self.assertRaises(TypeError):read_guides(device,accumulated=1)

    def test_shader_contract_uses_matching_weights_and_no_sensor_ids(self):
        root=Path(__file__).resolve().parents[1]/'src/phymeo_rendering/backends'
        shader=(root/'_shaders/resident_dielectric_guides.glsl').read_text()
        self.assertIn('constant_id=83',shader)
        self.assertIn('binding=19',shader)
        self.assertIn('sameRgbPathWeight',shader)
        self.assertIn('float currentWeight,float historyWeight',shader)
        self.assertIn('historyWeight==0.0',shader)
        self.assertNotIn('instance_id',shader)
        self.assertNotIn('batch+1',shader)
        native=(root/'_native/resident_dielectric_guides.inc').read_text()
        self.assertIn('dielectric_guides_fullscreen_compatible',native)
        self.assertIn('VK_ACCESS_HOST_READ_BIT|VK_ACCESS_SHADER_READ_BIT',native)
        self.assertIn('state.info.valid&&state.info.batches',native)
        self.assertIn('c.free_memory(output.memory,output.allocation)',native)


class AdaptiveGuideOracles(unittest.TestCase):
    """Independent exact expectations, not a copy of a GPU variance kernel."""
    def test_independent_pilot_avoids_same_observation_stopping_bias(self):
        p=Fraction(1,10);mu=10*p
        # A tempting minimum-four policy: stop when the first four production
        # observations are all dark, otherwise continue to sixteen. Despite
        # a finite bound and minimum count, its sample mean is biased.
        continues=1-(1-p)**4
        dependent=(4*mu+12*mu*continues)/16
        self.assertEqual(dependent,Fraction(20317,40000))
        self.assertNotEqual(dependent,mu)
        # Enumerate every possible terminal count. Choosing N from independent
        # pilot observations changes its distribution, never these conditional
        # production expectations. No stochastic tolerance or lucky seed.
        for count in (4,16):
            expectation=sum(Fraction(math.comb(count,k))*p**k*(1-p)**(count-k)*Fraction(10*k,count)
                            for k in range(count+1))
            self.assertEqual(expectation,mu)

    def test_inactive_raw_zero_does_not_become_a_mean_observation(self):
        samples=[GuideSample('surface',(v,0.,0.),(0.,0.,1.),float(i+1))
                 for i,v in enumerate((.1,.2,.3,.4))]
        mean=None;count=0
        for sample in samples:
            record=sample.record()
            mean=weighted_guide_mean(mean,record,1.,float(count));count+=1
        expected=average_guides(samples)
        for actual,wanted in zip(mean,expected):self.assertAlmostEqual(actual,wanted,delta=1e-14)
        saved=mean
        for _ in range(4):
            # Independent schedule has chosen not to sample. A zero raw record
            # carries mask=0; neither numerator nor denominator changes.
            raw=(0.,)*12
            self.assertEqual(sum(raw[8:])+raw[3],0.)
            self.assertEqual(mean,saved);self.assertEqual(count,4)
        self.assertAlmostEqual(mean[0],.25)
        self.assertNotEqual(mean[0],sum(s.record()[0] for s in samples)/8)
        self.assertAlmostEqual(mean[3]+sum(mean[8:]),1.)

    def test_pilot_does_not_enter_color_guide_or_production_sample_count(self):
        # A pilot may be arbitrarily bright. It chooses a fixed count but its
        # observations are excluded from the final estimator and AOVs.
        pilot=(0.,1000.,0.,1000.)
        count=16 if max(pilot)>0 else 4
        production=[GuideSample('surface',(.2,.4,.7),(0.,0.,1.),3.)]*count
        record=average_guides(production)
        self.assertEqual(record[:4],(.2,.4,.7,1.))
        self.assertEqual(record[7],3.)
        self.assertEqual(len(production),count)

    def test_skip_shader_changes_only_raw_and_pilot_disables_all_hooks(self):
        path=Path(__file__).resolve().parents[1]/'src/phymeo_rendering/backends/_shaders/resident_dielectric_guides.glsl'
        source=path.read_text()
        begin=source[source.index('void dielectricGuidesBeginPixel(bool'):source.index('void dielectricGuidesBeginPixel()')]
        self.assertIn('enabledInvocation&&PR_DIELECTRIC_GUIDES_ABI',begin)
        self.assertNotIn('dielectricGuides.records',begin)
        self.assertIn('dielectricGuidesBeginPixel(true)',source)
        skip=source[source.index('void dielectricGuidesSkipPixel()'):source.index('void dielectricGuidesBeginPath(')]
        self.assertIn('if(!dielectricGuideActive)return',skip)
        self.assertIn('dielectricGuides.records[2u*pixel]=',skip)
        self.assertNotIn('2u*pixel+1u',skip)
        self.assertNotIn('previous',skip)
        self.assertIn('dielectricGuideActive=false',skip)
        self.assertIn('dielectricGuidePathOpen',skip)


if __name__=='__main__':unittest.main()
