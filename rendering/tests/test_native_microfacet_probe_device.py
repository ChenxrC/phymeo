"""Same-fragment dynamic SSBO conformance: required numerical failures.

This is an isolated math probe, not a scene-quality/transport reference. It uses
production dmfSample and guide/linear publication machinery. Probe geometry
stores immutable FP32 input packets. No display-space interpretation is used.
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

from phymeo_rendering.assets import Mesh,Material
from phymeo_rendering.backends import UnsupportedRequestError
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.cameras import Camera
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest,RenderPath
from phymeo_rendering.scene import VisualScene,Instance,NodePose,Pose,SceneFrame,FrameKey
from phymeo_rendering.studio import StudioLighting

_FIXTURES=Path(__file__).parent/'data/microfacet-required-rejections-v1.json'


@unittest.skipUnless(os.environ.get('PHYMEO_NATIVE_GGX_DLL'),'explicit GGX GPU slot')
class NativeMicrofacetRequiredRejections(unittest.TestCase):
    def test_all_ten_required_numerical_failures_reject_and_invalidate_old_hdr_guides(self):
        cases=json.loads(_FIXTURES.read_text())['fixtures'];self.assertEqual(len(cases),10)
        lib=Path(os.environ['PHYMEO_NATIVE_GGX_DLL']);source=Path(os.environ['PHYMEO_NATIVE_GGX_PROBE_SOURCE'])
        output=Path(os.environ['PHYMEO_NATIVE_GGX_PROBE_OUTPUT']);output.mkdir(parents=True,exist_ok=False)
        # Preserve exact shader inputs/flags and test packets. The production
        # candidate stays immutable; only its fullscreen fragment is overridden.
        bundle=output/'bundle';bundle.mkdir()
        for name in ('resident_rayquery.vert.spv', 'resident_rayquery_dielectric_ggx.frag.spv', 'resident_sky.vert.spv', 'resident_linear.comp.spv'):
            shutil.copyfile(lib.parent/name,bundle/name)
        original=(source/'resident.frag').read_text()
        wrapper=original.replace('void main()', 'void productionMain()')
        wrapper+='''
void main(){
    // Retain identical production marker/capability declarations and functions.
    if(u.counts.z==0u){productionMain();return;}
    forwardDepth=0.0;instanceId=0u;valid=0u;
    uint inputIndex=uint(u.intrinsics.z),base=assets.meshes[scene.instances[0].binding.x].range.x+3u*inputIndex;
    vec3 optical=geometry.vertices[base].position.xyz;
    vec3 uniforms=geometry.vertices[base+1u].position.xyz;
    vec3 wo=geometry.vertices[base+2u].position.xyz;
    // First accepted batch establishes real readable HDR/AOV history. Second
    // batch uses the unchanged required-negative packet and MUST fail closed.
    if(uint(u.options.w)==0u)uniforms=vec3(.5);
    dielectricGuidesBeginPixel();dielectricGuidesBeginPath(1.0);
    dielectricCount(35u,1u);
    DmfSample value=dmfSampleWorld(-wo,vec3(0.0,0.0,1.0),optical.z,optical.x,optical.y,uniforms,true);
    if(!value.supported){dielectricFail(2048u);rgb=vec4(0.0,0.0,0.0,1.0);return;}
    if(!value.valid){dielectricCount(34u,1u);dielectricGuidesNull();}
    else dielectricGuidesOutcome(0u);
    dielectricGuidesCommitPixel(1.0,float(uint(u.options.w)));
    rgb=vec4(value.valid?value.wi+vec3(1.0):vec3(0.0),1.0);
}
'''
        path=output/'required_rejections.frag';path.write_text(wrapper,encoding='utf-8')
        compiler=Path(os.environ['PHYMEO_GLSLANG'])
        command=[str(compiler),'-V','--target-env','vulkan1.2','--glsl-version','460',
            '-DPR_RESIDENT_RAY_QUERY=1','-DPR_RESIDENT_LINEAR=1','-DPR_RESIDENT_DIELECTRIC=1',
            '-DPR_RESIDENT_GGX=1','-DPR_DIELECTRIC_CAMERA_PASS=1',f'-I{source}',str(path),'-o',
            str(bundle/'resident_rayquery_dielectric_ggx_camera.frag.spv')]
        compiled=subprocess.run(command,capture_output=True,text=True)
        (output/'compile.log').write_text(compiled.stdout+compiled.stderr,encoding='utf-8');self.assertEqual(compiled.returncode,0,compiled.stdout+compiled.stderr)
        packets=[]
        for case in cases:
            x=case['input'];packets.extend(((x['eta_i'],x['eta_t'],x['roughness_requested']),tuple(x['uniforms']),tuple(x['wo'])))
        raw=struct.pack('<'+str(3*len(packets))+'f',*(v for p in packets for v in p))
        normal_offset=len(raw);raw+=struct.pack('<'+str(3*len(packets))+'f',*((0,0,1)*len(packets)))
        index_offset=len(raw);raw+=struct.pack('<'+str(len(packets))+'H',*range(len(packets)))
        doc=dict(asset={'version':'2.0'},scene=0,scenes=[{'nodes':[0]}],nodes=[{'mesh':0}],
            meshes=[{'primitives':[{'attributes':{'POSITION':0,'NORMAL':1},'indices':2,'mode':4}]}],
            buffers=[{'byteLength':len(raw),'uri':'data:application/octet-stream;base64,'+base64.b64encode(raw).decode()}],
            bufferViews=[{'buffer':0,'byteOffset':0,'byteLength':normal_offset},
                {'buffer':0,'byteOffset':normal_offset,'byteLength':index_offset-normal_offset},
                {'buffer':0,'byteOffset':index_offset,'byteLength':len(raw)-index_offset}],
            accessors=[{'bufferView':0,'componentType':5126,'count':len(packets),'type':'VEC3',
                'min':[min(v[i] for v in packets) for i in range(3)],'max':[max(v[i] for v in packets) for i in range(3)]},
                {'bufferView':1,'componentType':5126,'count':len(packets),'type':'VEC3'},
                {'bufferView':2,'componentType':5123,'count':len(packets),'type':'SCALAR'}])
        mesh=output/'input-packets.gltf';mesh.write_text(json.dumps(doc),encoding='utf-8')
        scene=VisualScene('ggx-math-required-rejection',(Mesh('packets',str(mesh)),),(Material('data',(1,1,1),0,1),),
                          (Instance(1,'packets','data','packets'),))
        key=FrameKey(scene.key,'world',0,0,0,'authored');frame=SceneFrame(key,0.,(NodePose('packets',Pose()),))
        receipts=[]
        try:
            for index,case in enumerate(cases):
                owner=NativeBackend(library_path=lib,shader_directory=bundle,
                    device_index=int(os.environ.get('PHYMEO_NATIVE_GGX_DEVICE_INDEX','1')),
                    resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='ggx',
                    dielectric_camera_samples=1,dielectric_samples=1,dielectric_max_events=2,
                    dielectric_accumulation=True,dielectric_guides=True,validation=True,
                    studio=StudioLighting(environment_radiance=0,panel_strength=0)).open_scene(scene)
                camera=Camera('probe',key,Pose(),1,1,1,1,float(index),.5,.01,20)
                request=CaptureRequest(camera,RenderPath.RASTER,(Channel.RGB,))
                receipt=dict(index=index,input=case['input'])
                try:
                    owner.capture(frame,request)
                    self.assertEqual(owner.read_linear_mean()['batches'],1)
                    self.assertEqual(owner.read_denoising_guides()['rgb_history_batches'],1)
                    with self.assertRaisesRegex(RuntimeError,'dielectric transport failed'):
                        owner.capture(frame,request)
                    diagnostics=owner.diagnostics()['device'];receipt['failure']=diagnostics
                    self.assertTrue(diagnostics['resident_dielectric_info']['fatal_flags']&2048)
                    m=diagnostics['resident_dielectric_microfacet_info'];self.assertEqual(m['numerical_failure'],1);self.assertEqual(m['valid'],0)
                    self.assertEqual(diagnostics['resident_dielectric_guides_info']['valid'],0)
                    with self.assertRaises(UnsupportedRequestError):owner.read_linear_mean()
                    with self.assertRaises(UnsupportedRequestError):owner.read_denoising_guides()
                    receipt['old_hdr_and_guides_rejected']=True
                finally:
                    owner.close();closed=owner.diagnostics()['device'];receipt['closed']=closed
                    self.assertEqual(closed['validation_errors'],0);self.assertEqual(closed['validation_warnings'],0)
                    self.assertEqual([closed[n] for n in ('live_contexts','live_frames','live_resources')],[0,0,0])
                    t=closed['resident_telemetry'];self.assertEqual(t['allocation_count'],t['free_count'])
                    self.assertEqual(t['device_local_bytes_current'],0);self.assertEqual(t['host_visible_bytes_current'],0)
                    receipts.append(receipt)
        finally:
            source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.glob('*.glsl')}
            (output/'receipt.json').write_text(json.dumps(dict(scope='isolated dynamic-SSBO math probe; negative cases are rejection gates, not numerical-success/quality samples',
                shader_source_hashes=source_hashes,wrapper_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                fragment_sha256=hashlib.sha256((bundle/'resident_rayquery_dielectric_ggx_camera.frag.spv').read_bytes()).hexdigest(),
                fixture_sha256=hashlib.sha256(_FIXTURES.read_bytes()).hexdigest(),command=command,required=10,completed=len(receipts),receipts=receipts),indent=2),encoding='utf-8')


if __name__=='__main__':unittest.main()
