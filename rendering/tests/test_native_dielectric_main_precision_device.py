"""Real first-primary tie recovery and physical main-path precision oracles."""
from dataclasses import replace
from pathlib import Path
import ctypes as ct
import hashlib,math,os,struct,sys,unittest
from phymeo_rendering.assets import DielectricMaterial,Material
from phymeo_rendering.backends import BackendUnavailableError,UnsupportedRequestError
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.backends._native_device import _Counts
from phymeo_rendering.scene import VisualScene,Instance,Pose
from phymeo_rendering.studio import StudioLighting
from phymeo_rendering.environment import RadianceEnvironment
from test_native_dielectric_candidates import f32,exact_time
from test_native_dielectric_main_precision import O85,D85,WORLD85,TRIANGLES85
import test_native_dielectric_shadow_precision_device as shadow
fixture=shadow.fixture
@unittest.skipUnless(os.environ.get('PHYMEO_NATIVE_CANDIDATE_DLL'),'explicit main-precision GPU slot')
class MainPrecisionDevice(unittest.TestCase):
 setUp=shadow.WholeShadowDevice.setUp
 finish=shadow.WholeShadowDevice.finish
 open=shadow.WholeShadowDevice.open
 def shot(self,owner,frame,camera):
  try:return shadow.WholeShadowDevice.shot(self,owner,frame,camera)
  except Exception:
   self.records.append(dict(failed_draw=owner.diagnostics()['device']))
   output=os.environ.get('PHYMEO_NATIVE_CANDIDATE_OUTPUT')
   if output:
    import json
    directory=Path(output);directory.mkdir(parents=True,exist_ok=True);(directory/('failed-'+self._testMethodName+'.json')).write_text(json.dumps(self.records,indent=2),encoding='utf-8')
   raise
 compile_camera=shadow.WholeShadowDevice.compile_camera
 def scene(self,*,board=False,ior=1.,exterior_ior=1.,absorbing=True):
  water=fixture.sphere(self.root,'water',radius=.58,segments=128,rings=64)
  meshes=[water];materials=[DielectricMaterial('water',(1.,)*3,0.,0.,ior=ior,exterior_ior=exterior_ior,attenuation_color=(.2,)*3 if absorbing else (1.,)*3,attenuation_distance=1e-6 if absorbing else None)];instances=[Instance(7,'water','water','water')]
  if board:
   dummy=fixture.quad(self.root,'offscreen',100.,101.,100.,101.,-4.);target=fixture.quad(self.root,'board',-10.,10.,-10.,10.,-5.)
   meshes=[dummy,target,water];materials.append(Material('board',(0.,1.,0.),0.,1.));instances=[Instance(99,'offscreen','board','offscreen'),Instance(21,'board','board','board'),Instance(7,'water','water','water')]
  scene=VisualScene('main-precision-oracle',tuple(meshes),tuple(materials),tuple(instances))
  frame,camera=fixture.exposure(scene,width=1,height=1,camera_pose=Pose(O85),poses={'water':Pose((-.72,.044016642033021254,-3.)),**({'board':Pose((0.,0.,0.),(0.,math.sin(math.pi/12),0.,math.cos(math.pi/12)))} if board else {})})
  return scene,frame,camera
 def force_camera(self,name):
  vector='vec3('+','.join(repr(x) for x in D85)+')'
  return self.compile_camera(name,'dielectricGuidesBeginPixel();vec3 probeResult=dielectricCameraRay('+vector+',0u,true);dielectricGuidesCommitPixel(1.0,0.0);')
 def read_status(self,owner):
  device=owner.diagnostics()['device'];status=device['resident_dielectric_main_precision_info'];self.assertEqual(status['status_layout_abi'],4);return device,status
 def test_original_frame85_sixth_batch_recovers_quantized_primary_order(self):
  examples=Path(__file__).parents[1]/'examples';sys.path.insert(0,str(examples))
  try:
   from film_native_dielectric import demo_exposure
   from _dielectric_b2_io import state_digest
  finally:sys.path.remove(str(examples))
  scene,poses=fixture.demo_scene(self.root/'film85');frame,camera=demo_exposure(scene,poses,85,fps=30,total_frames=300,width=960,height=540)
  self.assertEqual(state_digest(frame,camera),'30bd9779efaa24b7472f5f83a056ebcfbcd66639dcdd3c6a6aaea6e5e105f8c6')
  hdr=examples/'materials/university_workshop_1k.hdr';env=RadianceEnvironment(str(hdr.resolve()),hashlib.sha256(hdr.read_bytes()).hexdigest(),strength=.075,yaw_degrees=25.,face_size=128)
  studio=StudioLighting(center_m=(0.,0.,-3.),scale_m=1.2,panel_strength=.8,environment_radiance=.35,environment_map=env)
  owner=self.open(scene,dielectric_camera_samples=16,dielectric_samples=8,dielectric_max_events=32,dielectric_smooth_normals=True,dielectric_accumulation=True,dielectric_guides=True,studio=studio,exposure=1.5,display_transform='pbr-neutral')
  per_batch=[]
  for index in range(8):
   self.shot(owner,frame,camera);per_batch.append(owner.diagnostics()['device']['resident_dielectric_main_precision_info'])
  device,status=self.read_status(owner);self.assertTrue(status['valid']);self.assertGreaterEqual(max(x['requests'] for x in per_batch),1);self.assertGreaterEqual(max(x['paths_completed'] for x in per_batch),8);self.assertEqual(owner.read_linear_mean()['batches'],8);self.assertEqual(owner.read_denoising_guides()['batches'],8)
  self.records.append(dict(state_sha256=state_digest(frame,camera),accepted_batches=8,main_precision=status,per_batch_main=per_batch,optical=device['resident_dielectric_info']))
 def test_original_frame152_all_eight_batches_fit_expanded_shadow_budget(self):
  examples=Path(__file__).parents[1]/'examples';sys.path.insert(0,str(examples))
  try:
   from film_native_dielectric import demo_exposure
   from _dielectric_b2_io import state_digest
  finally:sys.path.remove(str(examples))
  scene,poses=fixture.demo_scene(self.root/'film152');frame,camera=demo_exposure(scene,poses,152,fps=30,total_frames=300,width=960,height=540)
  self.assertEqual(state_digest(frame,camera),'8166914c462da82a5c057b7a58c66ded891be170f1209e371aa79049fc40a695')
  hdr=examples/'materials/university_workshop_1k.hdr';env=RadianceEnvironment(str(hdr.resolve()),hashlib.sha256(hdr.read_bytes()).hexdigest(),strength=.075,yaw_degrees=25.,face_size=128)
  studio=StudioLighting(center_m=(0.,0.,-3.),scale_m=1.2,panel_strength=.8,environment_radiance=.35,environment_map=env)
  owner=self.open(scene,dielectric_camera_samples=16,dielectric_samples=8,dielectric_max_events=32,dielectric_smooth_normals=True,dielectric_accumulation=True,dielectric_guides=True,studio=studio,exposure=1.5,display_transform='pbr-neutral')
  per_batch=[]
  for index in range(8):
   self.shot(owner,frame,camera);per_batch.append(owner.diagnostics()['device']['resident_dielectric_shadow_precision_info'])
  device,status=self.read_status(owner);self.assertTrue(status['valid']);self.assertGreaterEqual(max(x['attempts'] for x in per_batch),8);self.assertTrue(all(x['ray_budget']==16 and x['valid'] for x in per_batch));self.assertEqual(owner.read_linear_mean()['batches'],8);self.assertEqual(owner.read_denoising_guides()['batches'],8)
  self.records.append(dict(state_sha256=state_digest(frame,camera),accepted_batches=8,main_precision=status,per_batch_shadow=per_batch,optical=device['resident_dielectric_info']))
 def test_matched_ior_main_beer_preserves_true_micrometre_entry_and_exit(self):
  scene,frame,camera=self.scene();owner=self.open(scene,shader_directory=self.force_camera('beer'),dielectric_camera_samples=1,dielectric_samples=1,dielectric_accumulation=True,dielectric_guides=True)
  self.shot(owner,frame,camera);rgb=struct.unpack('<4f',owner.read_linear_batch()['data'])[:3]
  times=[exact_time(t,O85,D85,WORLD85) for t in TRIANGLES85];chord=float(times[1]-times[0])*math.sqrt(sum(x*x for x in D85));expected=math.exp(math.log(f32(.2))*chord/f32(1e-6))
  for channel in rgb:self.assertAlmostEqual(channel,expected,delta=3e-4)
  device,status=self.read_status(owner);self.assertEqual(device['resident_dielectric_info']['transmissions'],2);self.assertEqual(status['hits'],2);self.assertEqual(status['paths_completed'],1)
  guides=struct.unpack('<12f',owner.read_denoising_guides()['data']);self.assertAlmostEqual(guides[8],1.,delta=1e-6)
  self.records.append(dict(actual_rgb=rgb,reference_beer=expected,exact_physical_chord_m=chord,main_precision=status,guide_environment_coverage=guides[8]))
 def test_terminal_guides_span_both_interfaces_and_keep_opaque_world_normal(self):
  scene,frame,camera=self.scene(board=True);owner=self.open(scene,shader_directory=self.force_camera('guides'),dielectric_camera_samples=1,dielectric_samples=1,dielectric_accumulation=True,dielectric_guides=True)
  self.shot(owner,frame,camera);guides=struct.unpack('<12f',owner.read_denoising_guides()['data']);N=(.5,0.,math.sqrt(3.)/2.);expected=(-5.-sum(a*b for a,b in zip(O85,N)))/sum(a*b for a,b in zip(D85,N))*math.sqrt(sum(x*x for x in D85))
  for a,b in zip(guides[:4],(0.,1.,0.,1.)):self.assertAlmostEqual(a,b,delta=2e-5)
  for a,b in zip(guides[4:7],N):self.assertAlmostEqual(a,b,delta=2e-5)
  self.assertAlmostEqual(guides[7],expected,delta=2e-5);self.assertTrue(all(abs(x)<1e-6 for x in guides[8:]));device,status=self.read_status(owner);self.assertEqual(device['resident_dielectric_info']['transmissions'],2)
  self.records.append(dict(guide_record=guides,reference_terminal_distance_m=expected,main_precision=status,mesh_order=['offscreen','board','water'],first_indices=[0,6,12],BVH_roots=[0,1,2],target_rotation_y_degrees=30))
 def test_true_main_reflection_and_snell_branches_use_original_fresnel_rng(self):
  scene,frame,camera=self.scene(ior=1.333,absorbing=False);owner=self.open(scene,shader_directory=self.force_camera('snell'),dielectric_camera_samples=1,dielectric_samples=64,dielectric_max_events=32,dielectric_accumulation=True,dielectric_guides=True)
  self.shot(owner,frame,camera);rgb=struct.unpack('<4f',owner.read_linear_batch()['data'])[:3];device,status=self.read_status(owner);optics=device['resident_dielectric_info'];self.assertGreater(optics['reflections'],0);self.assertGreater(optics['transmissions'],0)
  for value in rgb:self.assertTrue(math.isfinite(value));self.assertGreaterEqual(value,0.);self.assertLessEqual(value,1.001)
  guides=struct.unpack('<12f',owner.read_denoising_guides()['data']);self.assertAlmostEqual(guides[3]+sum(guides[8:]),1.,delta=2e-5)
  self.records.append(dict(actual_rgb=rgb,main_precision=status,optical=optics,guide_record=guides,scope='64 original stratified Fresnel choices; terminal/truncation coverage and bounded physical transport'))
 def test_ng_reflection_misses_and_snell_continuation_matches_independent_oracle(self):
  scene,frame,camera=self.scene(ior=1.333,absorbing=False)
  vector='vec3('+','.join(repr(x) for x in D85)+')'
  body='if(!dmpBegin())dielectricFail(8u);DmpRay ray=dmpRay(u.camera.xyz,'+vector+',0.0lf,20.0lf);DmpHit hit;if(dmpNearest(ray,hit)!=1u)dielectricFail(1024u);vec3 N=dspFace(hit.slot,hit.primitive),R,T;float F;bool tir;dielectricDirectionsForNormal(ray.direction,N,1.0,dielectric.records[0].optical.x,R,T,F,tir);DmpRay reflected=ray;dmpAdvance(reflected,hit,R,false);DmpHit reflectedHit;uint reflectedState=dmpNearest(reflected,reflectedHit);dmpAdvance(ray,hit,T,false);uint transmittedState=dmpNearest(ray,hit);DielectricIntersection legacy=dmpLegacyHit(ray,hit);float ct;bool exitTir;dielectricFresnel(dot(T,legacy.face),dielectric.records[0].optical.x,1.0,ct,exitTir);vec3 environmentResult=dielectricCameraRay(vec3(1,0,0),0u,true);vec3 probeResult=vec3(F,legacy.distance,(reflectedState==0u&&transmittedState==1u&&exitTir&&all(greaterThan(environmentResult,vec3(.9999))))?1.0:0.0);'
  owner=self.open(scene,shader_directory=self.compile_camera('directions',body));self.shot(owner,frame,camera);rgb=struct.unpack('<4f',owner.read_linear_frame()['data'])[:3]
  self.assertAlmostEqual(rgb[0],.9555666447,delta=2e-5);self.assertAlmostEqual(rgb[1],.7473152730059087,delta=2e-5);self.assertEqual(rgb[2],1.);self.assertEqual(owner.diagnostics()['device']['resident_dielectric_main_precision_info']['paths_completed'],1)
  self.records.append(dict(actual_F_and_transmitted_segment_and_RT_pass=rgb,independent_transmitted_segment_m=.7473152730059087,reflection_proved_miss=True,next_exit_TIR=True))
 def test_missing_outer_medium_requests_recovery_before_committing_the_interface(self):
  # Both the entry and the exit are locally consistent by slot. The declared
  # exterior is water, so an otherwise empty stack must request a precise ray.
  scene,frame,camera=self.scene(ior=1.5,exterior_ior=1.333,absorbing=False)
  body="""
  uint stack[8]; stack[0]=0u;
  vec3 n=vec3(0.0,0.0,1.0);
  bool entry=dielectricMembership(0u,-n,n,stack,0u);
  bool exitHit=dielectricMembership(0u,n,n,stack,1u);
  vec3 probeResult=vec3(entry?1.0:0.0,exitHit?1.0:0.0,1.0);
  """
  owner=self.open(scene,shader_directory=self.compile_camera('exterior-membership',body),
                  dielectric_camera_samples=4,dielectric_samples=1)
  self.shot(owner,frame,camera)
  self.assertEqual(struct.unpack('<4f',owner.read_linear_frame()['data'])[:3],(0.,0.,1.))
  self.assertEqual(owner.diagnostics()['device']['resident_dielectric_info']['fatal_flags'],0)
 def test_forced_precision_keeps_genuine_missing_camera_seed_and_wrong_ior_failures(self):
  cube=fixture.box(self.root,'cube',(-1.,-1.,-1.),(1.,1.,1.));scene=VisualScene('unseeded-camera',(cube,),(DielectricMaterial('cube',(1.,)*3,0.,0.,ior=1.333),),(Instance(7,'cube','cube','cube'),));frame,camera=fixture.exposure(scene,width=1,height=1,camera_pose=Pose((.17,.11,0.)))
  owner=self.open(scene,shader_directory=self.force_camera('unseeded'),dielectric_camera_samples=1,dielectric_samples=1,dielectric_accumulation=True,dielectric_guides=True)
  with self.assertRaises(RuntimeError):self.shot(owner,frame,camera)
  device,status=self.read_status(owner);self.assertTrue(status['error_flags']&1);self.assertFalse(status['valid'])
  with self.assertRaises((RuntimeError,UnsupportedRequestError)):owner.read_linear_frame()
  scene,frame,camera=self.scene(exterior_ior=1.333);owner=self.open(scene,shader_directory=self.force_camera('wrong-ior'),dielectric_camera_samples=1,dielectric_samples=1,dielectric_accumulation=True,dielectric_guides=True)
  with self.assertRaises(RuntimeError):self.shot(owner,frame,camera)
  device,status=self.read_status(owner);self.assertTrue(status['error_flags']&4);self.assertFalse(status['valid'])
  self.records.append(dict(genuine_missing_seed_rejected=True,wrong_exterior_ior_rejected=True,old_hdr_readable=False))
 def test_old_layout2_native_refuses_new_bundle_before_device_and_legacy_remains_available(self):
  old_path=os.environ.get('PHYMEO_NATIVE_MAIN_OLD_DLL')
  if not old_path:self.skipTest('explicit frozen layout2 DLL unavailable')
  old=Path(old_path);build=Path(os.environ['PHYMEO_NATIVE_CANDIDATE_DLL']).parent;scene=fixture.slab_scene(self.root,ior=1.5)
  lib=ct.CDLL(str(old));lib.pr_counts.argtypes=[ct.POINTER(_Counts)];lib.pr_counts.restype=ct.c_int;before=_Counts();lib.pr_counts(ct.byref(before));self.assertEqual((before.live_contexts,before.live_frames,before.live_resources),(0,0,0))
  with self.assertRaisesRegex(BackendUnavailableError,'(status shader layout2|single-frame HDR)'):
   NativeBackend(library_path=old,shader_directory=build,resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='smooth',dielectric_camera_samples=4,dielectric_samples=4,device_index=1,validation=True).open_scene(scene)
  lib.pr_error.argtypes=[];lib.pr_error.restype=ct.c_char_p;native_error=lib.pr_error().decode();after=_Counts();lib.pr_counts(ct.byref(after));self.assertEqual((after.live_contexts,after.live_frames,after.live_resources),(0,0,0))
  frame,camera=fixture.exposure(scene,width=16,height=12);owner=self.open(scene,shader_directory=old.parent);self.shot(owner,frame,camera);device=owner.diagnostics()['device'];main=device['resident_dielectric_main_precision_info'];shadow_info=device['resident_dielectric_shadow_precision_info'];self.assertFalse(main['supported']);self.assertFalse(main['enabled']);self.assertFalse(main['valid']);self.assertEqual(main['status_layout_abi'],2)
  for key in ('requests','queries','nodes','triangle_tests','hits','budget_failures','ambiguous_failures','paths_completed'):self.assertEqual(main[key],0)
  self.assertEqual(shadow_info['shader_status_layout_abi'],2);self.assertEqual(shadow_info['ray_budget'],4)
  self.records.append(dict(old_native_error=native_error,old_native_live_counts=[0,0,0],new_native_legacy_layout2=main,legacy_shadow_budget=4))
 def test_subnormal_original_main_origin_and_direction_are_rejected_before_promotion(self):
  mesh=fixture.quad(self.root,'far-board',100.,101.,100.,101.,-2.);scene=VisualScene('main-input-profile',(mesh,),(Material('white',(1.,)*3,0.,1.),),(Instance(7,'far-board','white','board'),));frame,camera=fixture.exposure(scene,width=2,height=1)
  body='bool first=uint(gl_FragCoord.x)==0u;bool accepted=first?dmpBegin(u.camera.xyz,vec3(0,0,-1)):dmpBegin(vec3(0),vec3(u.camera.x,0,-1));vec3 probeResult=vec3(accepted?1.0:0.0);'
  owner=self.open(scene,shader_directory=self.compile_camera('main-input-profile',body));self.shot(owner,frame,camera);owner.read_linear_frame()
  with self.assertRaises(RuntimeError):self.shot(owner,frame,replace(camera,world_pose=Pose((1e-40,0.,0.))))
  device,status=self.read_status(owner);self.assertFalse(status['valid']);self.assertTrue(status['error_flags']&1024);self.assertEqual(status['queries'],0);self.assertEqual(status['triangle_tests'],0);self.assertGreaterEqual(status['ambiguous_failures'],1)
  with self.assertRaises((RuntimeError,UnsupportedRequestError)):owner.read_linear_frame()
  self.records.append(dict(dynamic_subnormal_original_origin_and_direction_rejected=True,main_precision=status,old_hdr_readable=False))
 def test_recovery_budget_exhaustion_rejects_and_invalidates_old_hdr(self):
  scene,frame,camera=self.scene();owner=self.open(scene,shader_directory=self.force_camera('budget'),dielectric_camera_samples=1,dielectric_samples=1,dielectric_accumulation=True,dielectric_guides=True);self.shot(owner,frame,camera);owner.read_linear_mean()
  with self.assertRaises(RuntimeError):self.shot(owner,frame,replace(camera,width=33))
  device,status=self.read_status(owner);self.assertFalse(status['valid']);self.assertTrue(status['error_flags']&512);self.assertGreaterEqual(status['budget_failures'],1)
  for read in (owner.read_linear_mean,owner.read_linear_batch,owner.read_denoising_guides):
   with self.assertRaises((RuntimeError,UnsupportedRequestError)):read()
  self.records.append(dict(main_precision=status,old_hdr_and_guides_readable=False))
if __name__=='__main__':unittest.main()
