"""Bounded whole-shadow GPU recovery, ordered submicrometre Beer and ABI gates."""
import ctypes as ct
import hashlib,json,math,os,shutil,struct,subprocess,sys
from pathlib import Path
from dataclasses import replace
from fractions import Fraction
import unittest
from phymeo_rendering.assets import DielectricMaterial,Material
from phymeo_rendering.backends import BackendUnavailableError,UnsupportedRequestError
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.scene import VisualScene,Instance,Pose
from phymeo_rendering.studio import StudioLighting
from phymeo_rendering.environment import RadianceEnvironment
from phymeo_rendering.backends._native_device import _Counts
import test_native_dielectric_candidates_device as existing
from test_native_dielectric_candidates import O58,D58,WORLD58,TRIANGLES58,exact_time,f32
fixture=existing.fixture

def replace_camera_probe_main(source, main):
 """Replace only the camera entrypoint branch, irrespective of line wrapping.

 The raster branch, all production helpers and caller-supplied probe body stay
 intact. There must be exactly one named camera branch and one camera main;
 an unexpected source shape is an instrumentation error, never a test pass.
 """
 import re
 anchor='#ifdef PR_DIELECTRIC_CAMERA_PASS\n'
 if source.count(anchor)!=1:raise ValueError('one production camera branch required')
 start=source.index(anchor)+len(anchor)
 tail=re.search(r'(?m)^#else[ \t]*\nvoid main[ \t]*\(',source[start:])
 if tail is None:raise ValueError('production raster branch delimiter missing')
 end=start+tail.start();original=source[start:end]
 if len(re.findall(r'\bvoid\s+main\s*\(',original))!=1 or 'residentDielectricCameraRadiance' not in original:
  raise ValueError('production camera main invocation unavailable')
 if not main.startswith('void main(){') or 'residentDielectricCameraRadiance' not in main:
  raise ValueError('measurement main must retain production camera function')
 return source[:start]+main+'\n'+source[end:]
@unittest.skipUnless(os.environ.get('PHYMEO_NATIVE_CANDIDATE_DLL'),'explicit whole-shadow GPU slot')
class WholeShadowDevice(unittest.TestCase):
 setUp=existing.CandidateDevice.setUp
 finish=existing.CandidateDevice.finish
 open=existing.CandidateDevice.open
 shot=existing.CandidateDevice.shot
 def compile_camera(self,name,body):
  repo=Path(__file__).parents[2];sources=repo/'rendering/src/phymeo_rendering/backends/_shaders';compiler=Path(os.environ.get('PHYMEO_NATIVE_CANDIDATE_GLSLANG',repo/'artifacts/rendering/g3-table/toolchain/glslang-16.6.0-windows-x86_64-release/bin/glslang.exe'))
  if not compiler.exists():self.skipTest('glslang unavailable')
  directory=self.root/name;directory.mkdir();build=Path(os.environ['PHYMEO_NATIVE_CANDIDATE_DLL']).parent
  for filename in ('resident_rayquery.vert.spv','resident_rayquery_dielectric.frag.spv','resident_sky.vert.spv','resident_linear.comp.spv'):shutil.copy2(build/filename,directory/filename)
  source=(sources/'resident.frag').read_text(encoding='utf-8')
  main='void main(){if(PR_DIELECTRIC_ABI!=4u||PR_DIELECTRIC_CANDIDATE_ABI!=1u||PR_DIELECTRIC_SHADOW_PRECISION_ABI!=2u)dielectricFail(8u);'+body+'if(u.options.w < -1.0)probeResult+=residentDielectricCameraRadiance();rgb=vec4(probeResult,1);forwardDepth=0;instanceId=0u;valid=0u;}'
  source=replace_camera_probe_main(source,main);fragment=directory/'probe.frag';fragment.write_text(source,encoding='utf-8')
  command=[str(compiler),'-V','--target-env','vulkan1.2','--glsl-version','460','-DPR_RESIDENT_RAY_QUERY=1','-DPR_RESIDENT_LINEAR=1','-DPR_RESIDENT_DIELECTRIC=1','-DPR_DIELECTRIC_CAMERA_PASS=1','-DPR_STUDIO_AREA_GRID=2','-I'+str(sources),str(fragment),'-o',str(directory/'resident_rayquery_dielectric_camera.frag.spv')]
  subprocess.run(command,check=True,capture_output=True)
  self.records.append(dict(compiler_sha256=hashlib.sha256(compiler.read_bytes()).hexdigest(),probe_shader_sha256=hashlib.sha256((directory/'resident_rayquery_dielectric_camera.frag.spv').read_bytes()).hexdigest(),source_mode='same production fragment/helper and flags with explicit measurement main'))
  return directory
 def oracle_scene(self):
  water=fixture.sphere(self.root,'water',radius=.58,segments=128,rings=64);board=fixture.quad(self.root,'board',-100.,100.,-100.,100.,-5.)
  scene=VisualScene('short-shadow',(water,board),(DielectricMaterial('water',(1.,)*3,0.,0.,ior=1.,attenuation_color=(.2,)*3,attenuation_distance=1e-6),Material('board',(1.,)*3,0.,1.)),(Instance(7,'water','water','water'),Instance(21,'board','board','board')))
  frame,camera=fixture.exposure(scene,width=1,height=1,poses={'water':Pose((-.72,.04217768952713511,-3.))});return scene,frame,camera
 def beer_probe(self,name):
  vec=lambda v:'vec3('+','.join(repr(x) for x in v)+')'
  return self.compile_camera(name,'vec3 probeResult=residentDielectricShadow('+vec(O58)+'+u.camera.xyz,'+vec(D58)+',5.815185546875);')
 def test_original_frame58_second_batch_orders_true_short_chord(self):
  examples=Path(__file__).parents[1]/'examples';sys.path.insert(0,str(examples))
  try:
   from film_native_dielectric import demo_exposure
   from _dielectric_b2_io import state_digest
  finally:sys.path.remove(str(examples))
  scene,poses=fixture.demo_scene(self.root/'film58');frame,camera=demo_exposure(scene,poses,58,fps=30,total_frames=300,width=960,height=540)
  self.assertEqual(state_digest(frame,camera),'53c8faeb95d8228403c13e7d00db748dc8985d1a291fd29b449ad7f6f2f193aa')
  hdr=examples/'materials/university_workshop_1k.hdr';env=RadianceEnvironment(str(hdr.resolve()),hashlib.sha256(hdr.read_bytes()).hexdigest(),strength=.075,yaw_degrees=25.,face_size=128)
  studio=StudioLighting(center_m=(0.,0.,-3.),scale_m=1.2,panel_strength=.8,environment_radiance=.35,environment_map=env)
  owner=self.open(scene,dielectric_camera_samples=16,dielectric_samples=8,dielectric_max_events=32,dielectric_smooth_normals=True,dielectric_accumulation=True,dielectric_guides=True,studio=studio,exposure=1.5,display_transform='pbr-neutral')
  for index in range(2):self.shot(owner,frame,camera)
  info=owner.diagnostics()['device']['resident_dielectric_shadow_precision_info'];self.assertTrue(info['valid']);self.assertEqual(info['shader_status_layout_abi'],4);self.assertEqual(owner.read_linear_mean()['batches'],2);self.assertEqual(owner.read_denoising_guides()['batches'],2)
  self.records.append(dict(state_sha256=state_digest(frame,camera),accepted_batches=2,shadow_precision=info))
 def test_matched_ior_submicrometre_beer_processes_both_interfaces(self):
  scene,frame,camera=self.oracle_scene();directory=self.beer_probe('beer');owner=self.open(scene,shader_directory=directory)
  self.shot(owner,frame,camera);rgba=struct.unpack('<4f',owner.read_linear_frame()['data']);times=[exact_time(tri,O58,D58,WORLD58) for tri in TRIANGLES58];chord=float(times[1]-times[0]);expected=math.exp(math.log(f32(.2))*chord/f32(1e-6))
  for channel in rgba[:3]:self.assertAlmostEqual(channel,expected,delta=3e-4)
  device=owner.diagnostics()['device'];p=device['resident_dielectric_shadow_precision_info'];self.assertEqual(p['attempts'],1);self.assertEqual(p['segments_completed'],1);self.assertEqual(p['hits'],2);self.assertGreater(p['triangle_tests'],0);self.assertLess(p['triangle_tests'],16130);self.assertGreater(p['node_tests'],0);self.assertEqual(device['resident_dielectric_info']['shadow_boundary_events'],2)
  self.records.append(dict(actual_rgb=list(rgba[:3]),reference_beer=expected,exact_chord_m=chord,shadow_precision=p,shadow_boundary_events=2))
 def test_ray_budget_exhaustion_invalidates_previous_hdr(self):
  scene,frame,camera=self.oracle_scene();owner=self.open(scene,shader_directory=self.beer_probe('budget'));self.shot(owner,frame,camera);self.assertTrue(owner.read_linear_frame()['data'])
  with self.assertRaises(RuntimeError):self.shot(owner,frame,replace(camera,width=owner.diagnostics()['device']['resident_dielectric_shadow_precision_info']['ray_budget']+1))
  device=owner.diagnostics()['device'];p=device['resident_dielectric_shadow_precision_info'];self.assertFalse(p['valid']);self.assertTrue(p['error_flags']&128);self.assertGreaterEqual(p['budget_failures'],1)
  with self.assertRaises((RuntimeError,UnsupportedRequestError)):owner.read_linear_frame()
  self.records.append(dict(failed_publication=True,old_hdr_readable=False,shadow_precision=p))
 def test_subnormal_source_ray_rejects_before_box_only_miss_can_publish(self):
  mesh=fixture.quad(self.root,'far-board',100.,101.,100.,101.,-2.);scene=VisualScene('profile-input',(mesh,),(Material('white',(1.,)*3,0.,1.),),(Instance(7,'far-board','white','board'),));frame,camera=fixture.exposure(scene,width=2,height=1)
  body='bool first=uint(gl_FragCoord.x)==0u;vec3 O=first?u.camera.xyz:vec3(0);vec3 D=first?vec3(0,0,-1):vec3(u.camera.x,0,-1);vec3 probeResult=dielectricShadowPrecision(O,D,10.0,dielectricShadowStack,0u);'
  owner=self.open(scene,shader_directory=self.compile_camera('input-profile',body));self.shot(owner,frame,camera);owner.read_linear_frame()
  with self.assertRaises(RuntimeError):self.shot(owner,frame,replace(camera,world_pose=Pose((1e-40,0.,0.))))
  info=owner.diagnostics()['device']['resident_dielectric_shadow_precision_info'];self.assertFalse(info['valid']);self.assertTrue(info['error_flags']&256);self.assertEqual(info['triangle_tests'],0);self.assertEqual(info['node_tests'],0);self.assertGreaterEqual(info['ambiguous_failures'],1)
  with self.assertRaises((RuntimeError,UnsupportedRequestError)):owner.read_linear_frame()
  self.records.append(dict(dynamic_subnormal_origin_and_direction_rejected=True,shadow_precision=info,old_hdr_readable=False))
 def test_unresolved_shared_edge_rejects_instead_of_guessing(self):
  mesh=fixture.quad(self.root,'plane',0.,1.,0.,1.,0.);scene=VisualScene('unresolved',(mesh,),(Material('white',(1.,)*3,0.,1.),),(Instance(7,'plane','white','plane'),));frame,camera=fixture.exposure(scene,width=1,height=1,camera_pose=Pose((.25,0.,2.)))
  body='vec3 probeResult=dielectricShadowPrecision(vec3(.5+u.camera.x,.5,1),vec3(0,0,-1),2.0,dielectricShadowStack,0u);';owner=self.open(scene,shader_directory=self.compile_camera('ambiguous',body));self.shot(owner,frame,camera);owner.read_linear_frame()
  with self.assertRaises(RuntimeError):self.shot(owner,frame,replace(camera,world_pose=Pose((0.,0.,2.))))
  p=owner.diagnostics()['device']['resident_dielectric_shadow_precision_info'];self.assertTrue(p['error_flags']&256);self.assertGreaterEqual(p['ambiguous_failures'],1);self.assertFalse(p['valid'])
  with self.assertRaises((RuntimeError,UnsupportedRequestError)):owner.read_linear_frame()
  self.records.append(dict(ambiguous_interval_rejected=True,old_hdr_readable=False,shadow_precision=p))
 def test_old_native_rejects_layout2_before_device_and_new_native_accepts_legacy(self):
  old_path=os.environ.get('PHYMEO_NATIVE_SHADOW_OLD_DLL')
  if not old_path:self.skipTest('explicit pre-layout2 native DLL unavailable')
  old=Path(old_path);build=Path(os.environ['PHYMEO_NATIVE_CANDIDATE_DLL']).parent;scene=fixture.slab_scene(self.root,ior=1.5)
  lib=ct.CDLL(str(old));lib.pr_counts.argtypes=[ct.POINTER(_Counts)];lib.pr_counts.restype=ct.c_int;before=_Counts();self.assertEqual(lib.pr_counts(ct.byref(before)),0);self.assertEqual((before.live_contexts,before.live_frames,before.live_resources),(0,0,0))
  with self.assertRaisesRegex(BackendUnavailableError,'single-frame HDR requires its software direct-light shader'):
   NativeBackend(library_path=old,shader_directory=build,resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='smooth',dielectric_camera_samples=4,dielectric_samples=4,device_index=1,validation=True).open_scene(scene)
  lib.pr_error.argtypes=[];lib.pr_error.restype=ct.c_char_p;native_error=lib.pr_error().decode();self.assertIn('single-frame HDR',native_error);after=_Counts();self.assertEqual(lib.pr_counts(ct.byref(after)),0);self.assertEqual((after.live_contexts,after.live_frames,after.live_resources),(0,0,0))
  frame,camera=fixture.exposure(scene,width=16,height=12);owner=self.open(scene,shader_directory=old.parent);self.shot(owner,frame,camera);info=owner.diagnostics()['device']['resident_dielectric_shadow_precision_info'];self.assertFalse(info['supported']);self.assertEqual(info['shader_status_layout_abi'],1)
  self.records.append(dict(native_error=native_error,old_native_live_counts=[0,0,0],new_native_legacy_shader_accepted=True,legacy_precision=info))
 def test_actual_gpu_t_intervals_enclose_fraction_and_are_strictly_ordered(self):
  vec=lambda v:'vec3('+','.join(repr(x) for x in v)+')'
  mat='mat4(vec4(1,0,0,0),vec4(0,1,0,0),vec4(0,0,1,0),vec4('+','.join(repr(row[3]) for row in WORLD58)+',1))'
  a,b,c=map(vec,TRIANGLES58[0]);x,y,z=map(vec,TRIANGLES58[1]);body='uint k=uint(gl_FragCoord.x);dvec2 distance;bool entering;uint found=dspIntersect('+vec(O58)+'+u.camera.xyz,'+vec(D58)+',5.815185546875lf,'+mat+',k/2u==0u?'+a+':'+x+',k/2u==0u?'+b+':'+y+',k/2u==0u?'+c+':'+z+',distance,entering);if(found!=1u||entering!=(k/2u==0u))dielectricFail(256u);double bound=k%2u==0u?distance.x:distance.y;uvec2 bits=unpackDouble2x32(bound);vec3 probeResult=vec3(float(bits.x&0x3fffffu),float((bits.x>>22u)|((bits.y&0xfffu)<<10u)),float(bits.y>>12u));'
  directory=self.compile_camera('distance',body);mesh=fixture.quad(self.root,'board',-100.,100.,-100.,100.,-2.);scene=VisualScene('distance-probe',(mesh,),(Material('white',(1.,)*3,0.,1.),),(Instance(7,'board','white','board'),));frame,camera=fixture.exposure(scene,width=4,height=1);owner=self.open(scene,shader_directory=directory);self.shot(owner,frame,camera);pixels=struct.unpack('<16f',owner.read_linear_frame()['data']);bounds=[]
  for i in range(4):
   a,b,c=map(int,pixels[4*i:4*i+3]);bounds.append(struct.unpack('<d',struct.pack('<II',a|((b&1023)<<22),(b>>10)|(c<<12)))[0])
  exact=[exact_time(tri,O58,D58,WORLD58) for tri in TRIANGLES58]
  for i,value in enumerate(exact):self.assertLessEqual(Fraction(bounds[2*i]),value);self.assertLessEqual(value,Fraction(bounds[2*i+1]))
  self.assertLess(bounds[1],bounds[2]);self.records.append(dict(GPU_t_interval_endpoints64=bounds,Fraction_times=[str(x) for x in exact],strict_interval_gap_m=bounds[2]-bounds[1],exact_chord_m=float(exact[1]-exact[0])))
if __name__=='__main__':unittest.main()
