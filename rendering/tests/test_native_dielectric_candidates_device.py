"""Actual precision-retry regression and GPU execution of its interval oracle."""
import importlib.util,hashlib,json,math,os,shutil,struct,subprocess,sys
from dataclasses import replace,asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from phymeo_rendering.assets import DielectricMaterial,Material
from phymeo_rendering.backends import BackendUnavailableError,UnsupportedRequestError
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.environment import RadianceEnvironment
from phymeo_rendering.scene import VisualScene,Instance,Pose
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest,RenderPath
from phymeo_rendering.studio import StudioLighting
from test_native_dielectric_candidates import O,D,WORLD,TRIANGLES,ulp_up,terms
from fractions import Fraction
spec=importlib.util.spec_from_file_location('candidate_fixture',Path(__file__).parents[1]/'examples/_dielectric_scene.py');fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
@unittest.skipUnless(os.environ.get('PHYMEO_NATIVE_CANDIDATE_DLL'),'explicit candidate-certification GPU slot')
class CandidateDevice(unittest.TestCase):
 def setUp(self):
  self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name);self.owners=[];self.records=[];self.addCleanup(self.finish)
 def finish(self):
  for owner in self.owners:
   owner.close();d=owner.diagnostics()['device'];self.assertEqual(d['validation_errors'],0);self.assertEqual(d['validation_warnings'],0);t=d['resident_telemetry'];self.assertEqual(t['allocation_count'],t['free_count'])
  if self.owners:
   for name in ('live_contexts','live_frames','live_resources'):self.assertEqual(self.owners[-1].diagnostics()['device'][name],0)
  output=os.environ.get('PHYMEO_NATIVE_CANDIDATE_OUTPUT')
  if output:
   p=Path(output);p.mkdir(parents=True,exist_ok=True);d=self.owners[-1].diagnostics()['device'] if self.owners else {}
   profile={k:d.get(k) for k in ('device_name','vendor_id','device_id','driver_version','api_version','device_uuid','validation_errors','validation_warnings','live_contexts','live_frames','live_resources')}
   (p/(self._testMethodName+'.json')).write_text(json.dumps(dict(test=self.id(),profile=profile,records=self.records,scope='finite measured conformance under binary64 arithmetic assumption; not a cross-Vulkan or all-input guarantee'),indent=2),encoding='utf-8')

 def open(self,scene,**extra):
  p=Path(os.environ['PHYMEO_NATIVE_CANDIDATE_DLL']);args=dict(library_path=p,resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='smooth',dielectric_camera_samples=4,dielectric_samples=4,device_index=1,validation=True,studio=StudioLighting(environment_radiance=1.,panel_strength=0.));args.update(extra);o=NativeBackend(**args).open_scene(scene);self.owners.append(o);return o
 def shot(self,o,f,c):return o.capture(f,CaptureRequest(c,RenderPath.RASTER,tuple(Channel)))
 def test_original_frame48_seventh_batch_retries_spurious_shadow_pair(self):
  examples=Path(__file__).parents[1]/'examples';sys.path.insert(0,str(examples))
  try:
   from film_native_dielectric import demo_exposure
   from _dielectric_b2_io import state_digest
  finally:sys.path.remove(str(examples))
  scene,base=fixture.demo_scene(self.root/'film48');hdr=examples/'materials/university_workshop_1k.hdr';env=RadianceEnvironment(str(hdr.resolve()),hashlib.sha256(hdr.read_bytes()).hexdigest(),strength=.075,yaw_degrees=25.,face_size=128)
  studio=StudioLighting(center_m=(0.,0.,-3.),scale_m=1.2,panel_strength=.8,environment_radiance=.35,environment_map=env)
  frame,camera=demo_exposure(scene,base,48,fps=30,total_frames=300,width=960,height=540)
  self.assertEqual(state_digest(frame,camera),'39bd6f9dc0e2b0af297c9cc4ee5aad906a8d56229a4d6ee113b3b5ebbada78b9')
  o=self.open(scene,dielectric_camera_samples=16,dielectric_samples=8,dielectric_max_events=32,dielectric_smooth_normals=True,dielectric_accumulation=True,dielectric_guides=True,studio=studio,display_transform='pbr-neutral',exposure=1.5)
  for index in range(7):self.shot(o,frame,camera);self.assertEqual(o.diagnostics()['device']['resident_dielectric_info']['fatal_flags'],0)
  status=o.diagnostics()['device']['resident_dielectric_info'];self.assertEqual(status['candidate_validation_abi_version'],1);precision=o.diagnostics()['device']['resident_dielectric_shadow_precision_info'];self.assertTrue(precision['valid']);self.assertEqual(o.read_linear_mean()['batches'],7);self.assertEqual(o.read_denoising_guides()['batches'],7)
  self.records.append(dict(state_sha256=state_digest(frame,camera),accepted_batches=7,optical=status,shadow_precision=precision))
 def test_gpu_interval_keeps_real_twenty_three_micrometre_chord_and_exact_edge(self):
  repo=Path(__file__).parents[2];compiler=Path(os.environ.get('PHYMEO_NATIVE_CANDIDATE_GLSLANG',repo/'artifacts/rendering/g3-table/toolchain/glslang-16.6.0-windows-x86_64-release/bin/glslang.exe'))
  if not compiler.exists():self.skipTest('explicit glslang tool unavailable')
  sources=repo/'rendering/src/phymeo_rendering/backends/_shaders';directory=self.root/'probe';directory.mkdir();build=Path(os.environ['PHYMEO_NATIVE_CANDIDATE_DLL']).parent
  for name in ('resident_rayquery.vert.spv','resident_linear.comp.spv'):shutil.copy2(build/name,directory/name)
  def vec(x):return 'vec3('+','.join(repr(v) for v in x)+')'
  matrix='mat4(vec4(1,0,0,0),vec4(0,1,0,0),vec4(0,0,1,0),vec4('+','.join(repr(r[3]) for r in WORLD)+',1))'
  def test(origin,tri):return 'dielectricCandidateOutside('+','.join((vec(origin)+'+u.camera.xyz',vec(D),matrix,*map(vec,tri)))+')'
  original='&&'.join(test(O,t) for t in TRIANGLES);valid='&&'.join('!'+test((*O[:2],ulp_up(O[2])),t) for t in TRIANGLES)
  edge='!dielectricCandidateOutside(vec3(.5,.5,1),vec3(0,0,-1),mat4(1),vec3(0),vec3(1,0,0),vec3(0,1,0))'
  arithmetic='precise double one=double(u.camera.x)+1.0lf; precise double a=one+1.4901161193847656e-8lf,b=one-1.4901161193847656e-8lf; precise double product=a*b; precise double residual=product-one; precise double fine=(one+9.0949470177292824e-13lf)-one; precise double wide=(double(u.camera.x)+16777217.0lf)-16777216.0lf; precise double even=one+1.1102230246251565e-16lf; precise double odd=(one+2.2204460492503131e-16lf)+1.1102230246251565e-16lf; precise double large=one*1.6069380442589903e60lf,small=one*6.2230152778611417e-61lf; precise double inverse=large*small; precise double fraction=one/10.0lf; bool arithmetic=residual == -2.2204460492503131e-16lf && fine==9.0949470177292824e-13lf && wide==1.0lf && even==one && odd==one+4.4408920985006262e-16lf && inverse==one && fraction==0.10000000000000001lf;'
  a0,b0,c0=map(vec,TRIANGLES[0]);a1,b1,c1=map(vec,TRIANGLES[1])
  packed='uint pixel=uint(gl_FragCoord.x)+uint(u.clipping.x)*uint(gl_FragCoord.y);uint group=(pixel/8u)%4u;vec3 origin='+vec(O)+'+u.camera.xyz;if(group>=2u)origin.z='+repr(ulp_up(O[2]))+';DcInterval det,uu,vv,ww;dielectricCandidateIntervals(origin,'+vec(D)+','+matrix+',group%2u==0u?'+a0+':'+a1+',group%2u==0u?'+b0+':'+b1+',group%2u==0u?'+c0+':'+c1+',det,uu,vv,ww);DcInterval terms[4]=DcInterval[4](det,uu,vv,ww);uint k=pixel%8u;double bound=k%2u==0u?terms[k/2u].low:terms[k/2u].high;uvec2 bits=unpackDouble2x32(bound);rgb=vec4(float(bits.x&0x3fffffu),float((bits.x>>22u)|((bits.y&0xfffu)<<10u)),float(bits.y>>12u),1.0);'
  source=(sources/'resident.frag').read_text(encoding='utf-8');old=next(x for x in source.splitlines() if 'rgb=vec4(u.counts.z' in x);replacement=arithmetic+'if(u.clipping.x==8.0){'+packed+'}else{rgb=vec4(float('+original+'),float('+valid+'),float(('+edge+')&&arithmetic),1.0);} if(u.options.w < -1.0)rgb+=vec4(residentDielectricRadiance(),0.0);';source=source.replace(old,replacement);fragment=directory/'probe.frag';fragment.write_text(source,encoding='utf-8')
  subprocess.run([str(compiler),'-V','--target-env','vulkan1.2','--glsl-version','460','-DPR_RESIDENT_RAY_QUERY=1','-DPR_RESIDENT_LINEAR=1','-DPR_RESIDENT_DIELECTRIC=1','-DPR_STUDIO_AREA_GRID=2','-I'+str(sources),str(fragment),'-o',str(directory/'resident_rayquery_dielectric.frag.spv')],check=True,capture_output=True)
  binary=(directory/'resident_rayquery_dielectric.frag.spv').read_bytes();words=struct.unpack('<%dI'%(len(binary)//4),binary);i=5;ops=[];names={};decor={};double_types=set()
  while i<len(words):
   count=words[i]>>16;op=words[i]&65535;a=words[i+1:i+count];ops.append((op,a));i+=count
   if op==5:names[a[0]]=struct.pack('<%dI'%(len(a)-1),*a[1:]).split(b'\0')[0].decode()
   if op==71:decor.setdefault(a[0],set()).add(a[1])
   if op==22 and a[1]==64:double_types.add(a[0])
  for op,a in ops:
   if op==23 and a[1] in double_types:double_types.add(a[0])
  function='';checked=0
  for op,a in ops:
   if op==54:function=names.get(a[1],'')
   if function.startswith('dc') and op in (129,131,133,136) and a[0] in double_types:
    self.assertIn(42,decor.get(a[1],()));self.assertNotIn(0,decor.get(a[1],()));checked+=1
  self.assertGreaterEqual(checked,15)

  mesh=fixture.quad(self.root,'probe-board',-100.,100.,-100.,100.,-2.);scene=VisualScene('candidate-probe',(mesh,),(Material('white',(1.,)*3,0.,1.),),(Instance(7,'probe-board','white','board'),));frame,camera=fixture.exposure(scene,width=4,height=4)
  owner=self.open(scene,shader_directory=directory,dielectric_camera_samples=1);self.shot(owner,frame,camera);rgba=struct.unpack('<64f',owner.read_linear_frame()['data']);self.assertTrue(all(x==1. for x in rgba))
  self.shot(owner,frame,replace(camera,width=8));rgb=struct.unpack('<128f',owner.read_linear_frame()['data']);bounds=[]
  for index in range(32):
   a,b,c=map(int,rgb[4*index:4*index+3]);lo=a|((b&1023)<<22);hi=(b>>10)|(c<<12);bounds.append(struct.unpack('<d',struct.pack('<II',lo,hi))[0])
  for group in range(4):
   origin=O if group<2 else (*O[:2],ulp_up(O[2]));exact=terms(TRIANGLES[group%2],origin,D,WORLD,Fraction)
   for k,value in enumerate(exact):self.assertLessEqual(Fraction(bounds[group*8+2*k]),value);self.assertLessEqual(value,Fraction(bounds[group*8+2*k+1]))
  self.records.append(dict(dynamic_input='uniform runtime camera values; no constant-only arithmetic',GPU_binary64_interval_endpoints=bounds,compiler_sha256=hashlib.sha256(compiler.read_bytes()).hexdigest(),probe_shader_sha256=hashlib.sha256(binary).hexdigest(),production_shader_sha256=hashlib.sha256((build/'resident_rayquery_dielectric.frag.spv').read_bytes()).hexdigest(),NoContraction_scalar_operations=checked,RelaxedPrecision_operations=0,arithmetic_and_exact_edge_rgb_pass=True))

 def test_wrong_exterior_ior_is_not_repaired_or_published(self):
  mesh=fixture.box(self.root,'bad',(-1.,-1.,-2.),(1.,1.,-1.));scene=VisualScene('wrong-ior',(mesh,),(DielectricMaterial('bad',(1.,)*3,0.,0.,ior=1.5,exterior_ior=1.333),),(Instance(7,'bad','bad','bad'),));frame,camera=fixture.exposure(scene,width=16,height=12);o=self.open(scene)
  with self.assertRaises(RuntimeError):self.shot(o,frame,camera)
  self.assertTrue(o.diagnostics()['device']['resident_dielectric_info']['fatal_flags']&4)
  with self.assertRaises((RuntimeError,UnsupportedRequestError)):o.read_linear_frame()
 def test_new_library_renders_explicit_legacy_bundle_and_rejects_mixed_camera(self):
  legacy=os.environ.get('PHYMEO_NATIVE_CANDIDATE_LEGACY')
  if not legacy:self.skipTest('explicit frozen legacy shader bundle unavailable')
  scene=fixture.slab_scene(self.root,ior=1.5);frame,camera=fixture.exposure(scene,width=16,height=12);o=self.open(scene,shader_directory=Path(legacy));self.shot(o,frame,camera);self.assertEqual(o.diagnostics()['device']['resident_dielectric_shadow_precision_info']['shader_status_layout_abi'],1)
  mixed=self.root/'mixed';mixed.mkdir();build=Path(os.environ['PHYMEO_NATIVE_CANDIDATE_DLL']).parent
  for name in ('resident_rayquery.vert.spv','resident_rayquery_dielectric.frag.spv','resident_sky.vert.spv'):shutil.copy2(build/name,mixed/name)
  shutil.copy2(Path(legacy)/'resident_rayquery_dielectric_camera.frag.spv',mixed/'resident_rayquery_dielectric_camera.frag.spv')
  with self.assertRaisesRegex(BackendUnavailableError,'ABI mismatch'):self.open(scene,shader_directory=mixed)
if __name__=='__main__':unittest.main()
