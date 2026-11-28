"""Fraction oracles for the FP64 outward interval candidate rejection."""
import ctypes as ct
from fractions import Fraction
import math,random,struct,unittest
from phymeo_rendering.backends._native_dielectric import ResidentDielectricInfo,dielectric_info
O=(.5530168414115906,1.1968576908111572,-4.999989986419678)
D=(-.3607345521450043,-.614896833896637,.7012648582458496)
WORLD=((1.,0.,0.,-.7200000286102295),(0.,1.,0.,.037994757294654846),(0.,0.,1.,-3.))
TRIANGLES=(((.33062824606895447,-.4458005726337433,-.16836510598659515),(.32530874013900757,-.43862807750701904,-.19539611041545868),(.3464393615722656,-.422137588262558,-.19539611041545868)),
 ((.32530874013900757,-.43862807750701904,-.19539611041545868),(.3399397134780884,-.4142177402973175,-.22195638716220856),(.3464393615722656,-.422137588262558,-.19539611041545868)))
def f32(x):return struct.unpack('f',struct.pack('f',x))[0]
def ulp_up(x):return struct.unpack('f',struct.pack('I',struct.unpack('I',struct.pack('f',x))[0]-1))[0]
class I:
 def __init__(self,a,b=None):self.a=float(a);self.b=float(a if b is None else b)
 @classmethod
 def out(cls,a,b):
  e=max(max(abs(a),abs(b))*2**-48,2**-900);return cls(a-e,b+e)
 def __add__(s,t):return I.out(s.a+t.a,s.b+t.b)
 def __sub__(s,t):return I.out(s.a-t.b,s.b-t.a)
 def __mul__(s,t):
  p=(s.a*t.a,s.a*t.b,s.b*t.a,s.b*t.b);return I.out(min(p),max(p))
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def dot(a,b):return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
def terms(triangle,origin,direction,world,kind):
 def vec(x):return tuple(kind(v) for v in x)
 def affine(p):return tuple(kind(row[3])+sum((kind(row[i])*kind(p[i]) for i in range(3)),kind(0)) for row in world)
 a,b,c=map(affine,triangle);e1,e2=sub(b,a),sub(c,a);d=vec(direction);s=sub(vec(origin),a);p=cross(d,e2);q=cross(s,e1)
 det,u,v=dot(e1,p),dot(s,p),dot(d,q);return det,u,v,det-u-v

def certified(values):
 det,*edge=values
 return (det.a>0 and any(x.b<0 for x in edge)) or (det.b<0 and any(x.a>0 for x in edge))
class CandidateIntervals(unittest.TestCase):
 def test_original_grazing_ray_is_certified_outside_both_reported_facets(self):
  for tri in TRIANGLES:
   exact=terms(tri,O,D,WORLD,Fraction);self.assertTrue(any(x/exact[0]<0 for x in exact[1:]));self.assertTrue(certified(terms(tri,O,D,WORLD,I)))
 def test_one_float_ulp_changes_to_valid_twenty_three_micrometre_chord(self):
  origin=(*O[:2],ulp_up(O[2]));times=[]
  for tri in TRIANGLES:
   det,*edge=terms(tri,origin,D,WORLD,Fraction);self.assertTrue(all(x/det>0 for x in edge));self.assertFalse(certified(terms(tri,origin,D,WORLD,I)))
   a,b,c=[tuple(sum(Fraction(row[i])*Fraction(p[i]) for i in range(3))+Fraction(row[3]) for row in WORLD) for p in tri];normal=cross(sub(b,a),sub(c,a));times.append(float(dot(sub(a,tuple(map(Fraction,origin))),normal)/dot(tuple(map(Fraction,D)),normal)))
  self.assertGreater(abs(times[1]-times[0]),2e-5);self.assertLess(abs(times[1]-times[0]),3e-5)
 def test_exact_shared_edge_stays_ambiguous_and_is_not_rejected(self):
  tri=((0.,0.,0.),(1.,0.,0.),(0.,1.,0.));world=((1.,0.,0.,0.),(0.,1.,0.,0.),(0.,0.,1.,0.))
  self.assertFalse(certified(terms(tri,(.5,.5,1.),(0.,0.,-1.),world,I)))
 def test_interval_contains_fraction_predicates_across_affine_scales(self):
  rng=random.Random(48)
  for index in range(256):
   scale=2.**rng.randrange(-30,31);tri=tuple(tuple(f32(rng.uniform(-2,2)*scale) for _ in range(3)) for _ in range(3));origin=tuple(f32(rng.uniform(-3,3)*scale) for _ in range(3));direction=tuple(f32(rng.uniform(-1,1)) for _ in range(3))
   world=tuple(tuple(f32(rng.uniform(-2,2)) for _ in range(4)) for _ in range(3));exact=terms(tri,origin,direction,world,Fraction);bounds=terms(tri,origin,direction,world,I)
   for value,bound in zip(exact,bounds):self.assertLessEqual(Fraction(bound.a),value);self.assertLessEqual(value,Fraction(bound.b))
   if certified(bounds):self.assertTrue(any(x/exact[0]<0 for x in exact[1:]))
 def test_optional_precision_uses_reserved_fields_without_changing_info_size(self):
  v=ResidentDielectricInfo();v.dielectric_abi_version=1;self.assertEqual(ct.sizeof(v),128);self.assertEqual(dielectric_info(v)['candidate_validation_abi_version'],0)
  v.reserved[:]=(1,1,4,4);d=dielectric_info(v);self.assertEqual(d['candidate_checks'],4);self.assertEqual(d['candidate_rejections'],4);self.assertIn('whole-call recovery',d['candidate_validation_trigger'])

# Original frame58 ray and source faces, before any FP32 world transform.
O58=(-3.0320889949798584,.22509123384952545,-4.999989986419678)
D58=(.736284077167511,.12921544909477234,.6642206907272339)
WORLD58=((1.,0.,0.,-.7200000286102295),(0.,1.,0.,.04217768833041191),(0.,0.,1.,-3.))
TRIANGLES58=(((-.08510367572307587,.5737223625183105,3.551475806322538e-17),(-.11301609128713608,.5681702494621277,-.028459250926971436),(-.1131523847579956,.5688554644584656,3.551475806322538e-17)),
 ((-.08500116318464279,.5730313062667847,.028459250926971436),(-.08510367572307587,.5737223625183105,3.551475806322538e-17),(-.1131523847579956,.5688554644584656,3.551475806322538e-17)))
def exact_time(triangle,origin,direction,world):
 a,b,c=[tuple(sum(Fraction(row[i])*Fraction(p[i]) for i in range(3))+Fraction(row[3]) for row in world) for p in triangle]
 e1,e2=sub(b,a),sub(c,a);s=sub(tuple(map(Fraction,origin)),a);d=tuple(map(Fraction,direction));return dot(e2,cross(s,e1))/dot(e1,cross(d,e2))
class WholeShadowPrecisionHost(unittest.TestCase):
 def test_true_submicrometre_order_and_beer_oracle(self):
  a,b=[exact_time(t,O58,D58,WORLD58) for t in TRIANGLES58];chord=float(b-a)
  self.assertGreater(chord,6e-7);self.assertLess(chord,6.4e-7)
  self.assertLess(abs(chord-6.183050171e-7),1e-15)
  self.assertGreater(math.exp(math.log(f32(.2))*chord/f32(1e-6)),.36)
 def test_optional_precision_shape_and_legacy_dll_absence(self):
  from types import SimpleNamespace
  from phymeo_rendering.backends._native_dielectric import ResidentDielectricShadowPrecisionInfo,query_shadow_precision
  self.assertEqual(ct.sizeof(ResidentDielectricShadowPrecisionInfo),64);self.assertEqual(ResidentDielectricShadowPrecisionInfo.attempts.offset,32)
  self.assertIsNone(query_shadow_precision(SimpleNamespace(_dielectric_requested=True,_handle=1,_lib=object())))

if __name__=='__main__':unittest.main()
