"""Independent exact geometry and layout oracles for main precision recovery."""
import ctypes as ct
from fractions import Fraction
import itertools,math,random,unittest
from types import SimpleNamespace
from test_native_dielectric_candidates import I,f32,terms,exact_time
from phymeo_rendering.backends._native_dielectric import ResidentDielectricMainPrecisionInfo,query_main_precision
O85=(.1956295222043991,-.02079116925597191,.04662875831127167)
D85=(-.12998244166374207,-.06674756854772568,-.9892670512199402)
WORLD85=((1.,0.,0.,-.7200000286102295),(0.,1.,0.,.04401664063334465),(0.,0.,1.,-3.))
TRIANGLES85=(((.496883362531662,-.29782041907310486,-.028459250926971436),(.4950870871543884,-.296743780374527,-.05684994161128998),(.5090512633323669,-.2720935642719269,-.05684994161128998)),
 ((.4950870871543884,-.296743780374527,-.05684994161128998),(.505977988243103,-.2704508602619171,-.08510367572307587),(.5090512633323669,-.2720935642719269,-.05684994161128998)))
class MainPrecisionHost(unittest.TestCase):
 def test_original_primary_has_two_true_ordered_interfaces_and_nontrivial_absorption(self):
  times=[]
  for triangle in TRIANGLES85:
   det,*edges=terms(triangle,O85,D85,WORLD85,Fraction)
   self.assertTrue(all(x/det>0 for x in edges));times.append(exact_time(triangle,O85,D85,WORLD85))
  self.assertLess(times[0],times[1]);chord=float(times[1]-times[0]);self.assertAlmostEqual(chord,9.965859146215e-7,delta=1e-17)
  beer=math.exp(math.log(f32(.2))*chord/f32(1e-6));self.assertAlmostEqual(beer,.20110197863556376,delta=1e-13)
  # The old 4-ULP-at-z3 offset exceeds this entire chord; a first-hit-only
  # replacement is insufficient even when the strict medium error vanishes.
  self.assertGreater(4.7683716e-7*3.,chord)
 def test_interval_affine_node_bounds_contain_all_exact_corners(self):
  rng=random.Random(85)
  for _ in range(128):
   scale=2.**rng.randrange(-30,31);low=[f32(rng.uniform(-2,0)*scale) for _ in range(3)];high=[f32(rng.uniform(0,2)*scale) for _ in range(3)]
   world=[[f32(rng.uniform(-2,2)*scale if j==3 else rng.uniform(-3,3)) for j in range(4)] for k in range(3)]
   bound=[]
   for row in world:
    value=I(row[3])
    for j in range(3):value=value+I(row[j])*I(low[j],high[j])
    bound.append(value)
   for corner in itertools.product(*zip(low,high)):
    for row,b in zip(world,bound):
     exact=Fraction(row[3])+sum(Fraction(row[j])*Fraction(corner[j]) for j in range(3))
     self.assertLessEqual(Fraction(b.a),exact);self.assertLessEqual(exact,Fraction(b.b))
 def test_optional_main_info_shape_and_old_dll_absence(self):
  self.assertEqual(ct.sizeof(ResidentDielectricMainPrecisionInfo),80)
  self.assertEqual(ResidentDielectricMainPrecisionInfo.requests.offset,40)
  self.assertEqual(ResidentDielectricMainPrecisionInfo.paths_completed.offset,68)
  self.assertIsNone(query_main_precision(SimpleNamespace(_dielectric_requested=True,_handle=1,_lib=object())))
 def test_closed_cached_main_info_is_explicitly_invalid(self):
  device=SimpleNamespace(_dielectric_requested=True,_handle=None,_dielectric_main_precision_info={'supported':1,'enabled':1,'valid':1,'requests':2})
  self.assertEqual(query_main_precision(device),{'supported':1,'enabled':1,'valid':0,'requests':2})
 def test_optional_main_info_retains_scope_and_budget_units(self):
  def query(handle,pointer):
   v=ct.cast(pointer,ct.POINTER(ResidentDielectricMainPrecisionInfo)).contents
   v.precision_abi_version=1;v.supported=v.enabled=v.valid=1;v.request_budget=32;v.query_budget=256;v.node_budget=16384;v.triangle_budget=4096;v.path_query_budget=33;v.status_layout_abi=3;v.requests=1;v.queries=10;v.paths_completed=8;return 0
  device=SimpleNamespace(_dielectric_requested=True,_handle=1,_dielectric_main_precision_query=query)
  info=query_main_precision(device);self.assertEqual(info['requests'],1);self.assertEqual(info['paths_completed'],8);self.assertEqual(info['status_layout_abi'],3)
  self.assertIn('per nearest query',info['budgets']);self.assertIn('not a Vulkan-wide guarantee',info['arithmetic']);self.assertIn('no interface offsets',info['distance'])
 def test_shadow_info_v2_nodes_and_legacy_unknown_are_not_conflated(self):
  from phymeo_rendering.backends._native_dielectric import ResidentDielectricShadowPrecisionInfo,query_shadow_precision
  def query(version):
   def read(handle,pointer):
    v=ct.cast(pointer,ct.POINTER(ResidentDielectricShadowPrecisionInfo)).contents;v.precision_abi_version=version;v.supported=v.enabled=v.valid=1;v.ray_budget=16 if version==2 else 4;v.reserved0=4 if version==2 else 2;v.reserved1=27;v.attempts=2;return 0
   return read
  for version in (1,2):
   info=query_shadow_precision(SimpleNamespace(_dielectric_requested=True,_handle=1,_dielectric_shadow_precision_query=query(version)))
   self.assertEqual(info['node_tests'],27 if version==2 else None);self.assertEqual(info['node_budget'],16384 if version==2 else None);self.assertEqual(info['attempts'],2);self.assertEqual(info['shader_status_layout_abi'],4 if version==2 else 2)
if __name__=='__main__':unittest.main()
