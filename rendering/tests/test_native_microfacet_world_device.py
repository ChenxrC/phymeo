"""Measured world-space sampler conformance on dynamic GPU SSBO packets.

Raw world float bits are read via exact uint16 lanes. f/pdf/weight are evaluated
against an independent CPU BSDF at that ACTUAL returned GPU world direction.
Finite fixtures are evidence for this bundle/device, not a universal proof.
"""
import base64
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import unittest

from phymeo_rendering.assets import Mesh,Material
from phymeo_rendering.backends import UnsupportedRequestError
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.cameras import Camera
from phymeo_rendering.dielectric_microfacet_world import sample_dielectric_world,eval_dielectric_world
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest,RenderPath
from phymeo_rendering.scene import VisualScene,Instance,NodePose,Pose,SceneFrame,FrameKey
from phymeo_rendering.studio import StudioLighting

_FIXTURES=Path(__file__).parent/'data/microfacet-world-fixtures-v4.json'


def expectation(x):
    a=sample_dielectric_world(tuple(x['incident']),tuple(x['oriented_ng']),x['roughness'],x['eta_i'],x['eta_t'],tuple(x['uniforms']),x['u_branch'],x['mode'])
    return {n:getattr(a,n) for n in ('wi','f','pdf','weight','event','delta','valid','supported')}


@unittest.skipUnless(os.environ.get('PHYMEO_NATIVE_GGX_DLL'),'explicit GGX GPU slot')
class NativeMicrofacetWorldConformance(unittest.TestCase):
    def test_world_sampler_exact_direction_bits_and_actual_ray_pdf_including_min_encoding(self):
        import numpy as np
        data=json.loads(_FIXTURES.read_text());cases=list(data['fixtures']);self.assertEqual(len(cases),360)
        old=data['legacy_two_cast_counterexample'];cases.append(dict(input=old['input'],expected_cpu=old['new_expected_cpu']))
        identities=data['identity_fixtures'];self.assertEqual(len(identities),4);cases.extend(identities)
        minimum=struct.unpack('<I',struct.pack('<f',.02))[0]
        low,high=(struct.unpack('<f',struct.pack('<I',minimum+i))[0] for i in (-1,1))
        base=next(c for c in cases if c['input']['roughness']==struct.unpack('<f',struct.pack('<I',minimum))[0])
        upper=dict(base['input'],roughness=high);cases.append(dict(input=upper,expected_cpu=expectation(upper)))
        matched=dict(base['input'],roughness=struct.unpack('<f',struct.pack('<f',.3))[0],eta_i=1.3329999446868896,eta_t=1.3329999446868896)
        cases.append(dict(input=matched,expected_cpu=expectation(matched)))
        positive_count=len(cases);negative=dict(base['input'],roughness=low)
        all_inputs=[c['input'] for c in cases]+[negative]
        lib=Path(os.environ['PHYMEO_NATIVE_GGX_DLL']);source=Path(os.environ['PHYMEO_NATIVE_GGX_PROBE_SOURCE'])
        output=Path(os.environ['PHYMEO_NATIVE_GGX_WORLD_OUTPUT']);output.mkdir(parents=True,exist_ok=False)
        bundle=output/'bundle';bundle.mkdir()
        for name in ('resident_rayquery.vert.spv', 'resident_rayquery_dielectric_ggx.frag.spv', 'resident_sky.vert.spv', 'resident_linear.comp.spv'):
            shutil.copyfile(lib.parent/name,bundle/name)
        wrapper=(source/'resident.frag').read_text().replace('void main()', 'void productionMain()')+'''
void main(){
    if(u.counts.z==0u){productionMain();return;}
    forwardDepth=0.0;instanceId=0u;valid=0u;
    bool negative=uint(u.intrinsics.w)==4u;uint mode=uint(u.options.w);
    uint packet=negative?(mode==0u?0u:uint(u.intrinsics.z)):uint(gl_FragCoord.x);
    uint base=assets.meshes[scene.instances[0].binding.x].range.x+6u*packet;
    vec3 optical=geometry.vertices[base].position.xyz,uniforms=geometry.vertices[base+1u].position.xyz;
    vec3 incident=geometry.vertices[base+2u].position.xyz,normal=geometry.vertices[base+3u].position.xyz;
    dielectricGuidesBeginPixel();dielectricGuidesBeginPath(1.0);dielectricCount(35u,1u);
    DmfSample value=dmfSampleWorld(incident,normal,optical.z,optical.x,optical.y,uniforms,true);
    if(!value.supported){dielectricFail(2048u);rgb=vec4(0.0,0.0,0.0,1.0);return;}
    if(value.valid)dielectricGuidesOutcome(0u);else{dielectricCount(34u,1u);dielectricGuidesNull();}
    dielectricGuidesCommitPixel(1.0,float(mode));
    if(mode<3u){uint bits=floatBitsToUint(value.wi[mode]);float flag=mode==0u?(value.supported?1.0:0.0):(mode==1u?(value.valid?1.0:0.0):(value.delta?1.0:0.0));
        rgb=vec4(float(bits&65535u),float(bits>>16),flag,1.0);}
    else rgb=vec4(value.f,value.pdf,value.weight,1.0);
}
'''
        frag=output/'world_sampler_conformance.frag';frag.write_text(wrapper,encoding='utf-8')
        command=[os.environ['PHYMEO_GLSLANG'],'-V','--target-env','vulkan1.2','--glsl-version','460',
            '-DPR_RESIDENT_RAY_QUERY=1','-DPR_RESIDENT_LINEAR=1','-DPR_RESIDENT_DIELECTRIC=1','-DPR_RESIDENT_GGX=1',
            '-DPR_DIELECTRIC_CAMERA_PASS=1',f'-I{source}',str(frag),'-o',str(bundle/'resident_rayquery_dielectric_ggx_camera.frag.spv')]
        compiled=subprocess.run(command,capture_output=True,text=True);(output/'compile.log').write_text(compiled.stdout+compiled.stderr,encoding='utf-8')
        self.assertEqual(compiled.returncode,0,compiled.stdout+compiled.stderr)
        vertices=[]
        for x in all_inputs:
            vertices.extend(((x['eta_i'],x['eta_t'],x['roughness']),(*x['uniforms'],x['u_branch']),tuple(x['incident']),tuple(x['oriented_ng']),(.2,.3,.4),(-2,-2,-2)))
        positions=struct.pack('<'+str(3*len(vertices))+'f',*(v for p in vertices for v in p))
        normals=struct.pack('<'+str(3*len(vertices))+'f',*((0,0,1)*len(vertices)))
        indices=struct.pack('<'+str(len(vertices))+'H',*range(len(vertices)));raw=positions+normals+indices
        document=dict(asset={'version':'2.0'},scene=0,scenes=[{'nodes':[0]}],nodes=[{'mesh':0}],
            meshes=[{'primitives':[{'attributes':{'POSITION':0,'NORMAL':1},'indices':2,'mode':4}]}],
            buffers=[{'byteLength':len(raw),'uri':'data:application/octet-stream;base64,'+base64.b64encode(raw).decode()}],
            bufferViews=[{'buffer':0,'byteOffset':0,'byteLength':len(positions)},
                {'buffer':0,'byteOffset':len(positions),'byteLength':len(normals)},
                {'buffer':0,'byteOffset':len(positions)+len(normals),'byteLength':len(indices)}],
            accessors=[{'bufferView':0,'componentType':5126,'count':len(vertices),'type':'VEC3',
                'min':[min(v[i] for v in vertices) for i in range(3)],'max':[max(v[i] for v in vertices) for i in range(3)]},
                {'bufferView':1,'componentType':5126,'count':len(vertices),'type':'VEC3'},
                {'bufferView':2,'componentType':5123,'count':len(vertices),'type':'SCALAR'}])
        mesh=output/'world-input-packets.gltf';mesh.write_text(json.dumps(document),encoding='utf-8')
        (output/'actual-fixtures.json').write_text(json.dumps(dict(positive=cases,negative_lower_encoded_roughness=negative),indent=2),encoding='utf-8')
        scene=VisualScene('ggx-world-math-packets',(Mesh('packets',str(mesh)),),(Material('data',(1,1,1),0,1),),(Instance(1,'packets','data','packets'),))
        key=FrameKey(scene.key,'world',0,0,0,'authored');frame=SceneFrame(key,0.,(NodePose('packets',Pose()),))
        def open_owner():
            return NativeBackend(library_path=lib,shader_directory=bundle,device_index=int(os.environ.get('PHYMEO_NATIVE_GGX_DEVICE_INDEX','1')),
                resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='ggx',
                dielectric_camera_samples=1,dielectric_samples=1,dielectric_max_events=2,dielectric_accumulation=True,
                dielectric_guides=True,validation=True,studio=StudioLighting(environment_radiance=0,panel_strength=0)).open_scene(scene)
        receipts=[];errors=[];raw_hashes=[]
        def close(owner):
            owner.close();d=owner.diagnostics()['device'];receipts.append(d)
            self.assertEqual(d['validation_errors'],0);self.assertEqual(d['validation_warnings'],0)
            self.assertEqual([d[n] for n in ('live_contexts','live_frames','live_resources')],[0,0,0])
            t=d['resident_telemetry'];self.assertEqual(t['allocation_count'],t['free_count']);self.assertEqual(t['device_local_bytes_current'],0);self.assertEqual(t['host_visible_bytes_current'],0)
        try:
            owner=open_owner()
            try:
                camera=Camera('world-probe',key,Pose(),positive_count,1,positive_count,1,positive_count/2,.5,.01,20)
                batches=[]
                for mode in range(4):
                    owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,(Channel.RGB,)))
                    raw_batch=owner.read_linear_batch()['data'];raw_hashes.append(hashlib.sha256(raw_batch).hexdigest())
                    (output/f'raw-mode-{mode}.rgba32f').write_bytes(raw_batch)
                    batches.append(np.frombuffer(raw_batch,'<f4').reshape(positive_count,4).copy())
                bits=np.stack([(a[:,0].astype(np.uint32)|(a[:,1].astype(np.uint32)<<16)) for a in batches[:3]],axis=-1)
                actual=bits.copy().view('<f4');metrics=[]
                for i,c in enumerate(cases):
                    x=c['input'];expected=c['expected_cpu'];supported=bool(batches[0][i,2]);valid=bool(batches[1][i,2]);delta=bool(batches[2][i,2])
                    self.assertEqual((supported,valid,delta),(expected['supported'],expected['valid'],expected['delta']),(i,x,expected,actual[i]))
                    if not valid:
                        np.testing.assert_array_equal(batches[3][i,:3],0);continue
                    np.testing.assert_allclose(actual[i],expected['wi'],atol=2e-7,rtol=0,err_msg=str((i,x)))
                    reference=expected if delta else eval_dielectric_world(tuple(x['incident']),tuple(x['oriented_ng']),tuple(map(float,actual[i])),x['roughness'],x['eta_i'],x['eta_t'],x['mode'])
                    if delta:
                        f,pdf,w=reference['f'],reference['pdf'],reference['weight']
                        if x['eta_i']==x['eta_t']:np.testing.assert_array_equal(bits[i],np.asarray(x['incident'],dtype='<f4').view('<u4'))
                    else:
                        self.assertTrue(reference.supported,(i,x,actual[i],reference))
                        f,pdf=reference.f,reference.pdf
                        self.assertGreater(pdf,0.,(i,x,actual[i],reference))
                        n=np.asarray(x['oriented_ng'],dtype=np.float64);n/=np.linalg.norm(n)
                        direction=actual[i].astype(np.float64);direction/=np.linalg.norm(direction)
                        w=f*abs(float(n@direction))/pdf
                    np.testing.assert_allclose(batches[3][i,:3],(f,pdf,w),rtol=3e-5,atol=2e-7,err_msg=str((i,x,actual[i])))
                    metrics.append(dict(index=i,direction=list(map(float,actual[i])),expected_at_actual_ray=[f,pdf,w],gpu=list(map(float,batches[3][i,:3]))))
                (output/'actual-ray-comparison.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
            finally:close(owner)
            owner=open_owner()
            try:
                camera=Camera('below-min-probe',key,Pose(),1,1,1,1,float(positive_count),4.5,.01,20)
                request=CaptureRequest(camera,RenderPath.RASTER,(Channel.RGB,));owner.capture(frame,request)
                self.assertEqual(owner.read_linear_mean()['batches'],1);owner.read_denoising_guides()
                with self.assertRaisesRegex(RuntimeError,'dielectric transport failed'):owner.capture(frame,request)
                failed=owner.diagnostics()['device'];self.assertTrue(failed['resident_dielectric_info']['fatal_flags']&2048)
                self.assertEqual(failed['resident_dielectric_guides_info']['valid'],0)
                with self.assertRaises(UnsupportedRequestError):owner.read_linear_mean()
                with self.assertRaises(UnsupportedRequestError):owner.read_denoising_guides()
            finally:close(owner)
        except BaseException as exc:
            errors.append(str(exc));raise
        finally:
            (output/'receipt.json').write_text(json.dumps(dict(scope='finite same-fragment dynamic-SSBO world sampling conformance; not image quality or all-input proof',
                positive_fixtures=positive_count,actual_min_roughness=struct.unpack('<f',struct.pack('<I',minimum))[0],
                upper_neighbour=high,below_min_rejection=low,fixture_sha256=hashlib.sha256(_FIXTURES.read_bytes()).hexdigest(),
                world_direction_readback='exact float32 bits through two uint16 lanes per component',
                evaluation='independent CPU world BSDF/PDF evaluated at actual GPU-returned bit-preserved world direction',
                wrapper_sha256=hashlib.sha256(frag.read_bytes()).hexdigest(),fragment_sha256=hashlib.sha256((bundle/'resident_rayquery_dielectric_ggx_camera.frag.spv').read_bytes()).hexdigest(),
                command=command,raw_hashes=raw_hashes,errors=errors,closed=receipts),indent=2),encoding='utf-8')


if __name__=='__main__':unittest.main()
