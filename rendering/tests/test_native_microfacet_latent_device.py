"""Opt-in same-fragment PRECAST binary64 VNDF conformance, never image quality.

CPU-only fixture/precision checks run by default. GPU execution requires the
additional explicit PHYMEO_NATIVE_GGX_LATENT_GPU=1 queue authorization flag.
No shared shader/native/device test file is edited by this harness. Each of9
pixel states recomputes frame, wo and VNDF with the same uniforms. Binary64
wi/m are preserved as four uint16 lanes, not interpreted as display colors.
The final direction derivatives are calculated from those exact readbacks;
this does not claim production GPU footprint propagation is implemented.
"""
import base64
from dataclasses import asdict
from fractions import Fraction
import hashlib,json,math,os,shutil,struct,subprocess,unittest
from pathlib import Path

from phymeo_rendering.dielectric_microfacet_world import (
    sample_dielectric_world_latent,_world_inputs,world_frame,
)
from phymeo_rendering.dielectric_microfacet_differentials import world_fixed_uniform_differentials

_FIXTURES=Path(__file__).parent/'data/microfacet-latent-fixtures-v2.json'
_STATES=9

def _fraction_fma(a,b,c):
    # Python3.11/3.12 have no math.fma. Correctly round the exact dyadic
    # product+sum once, rather than degrading the frozen FMA envelope to a*b+c.
    return float(Fraction(a)*Fraction(b)+Fraction(c))

_fma=getattr(math,'fma',_fraction_fma)

def _f32(x):return struct.unpack('<f',struct.pack('<f',x))[0]
def _unit(v):return tuple(x/math.hypot(*v) for x in v)
def _dot(a,b):return math.fsum(x*y for x,y in zip(a,b))
def _norm(v):return math.sqrt(_dot(v,v))
def _difference(a,b):return tuple(x-y for x,y in zip(a,b))
def _state_amount(case,state):
    if state==0:return None,0.
    return (state-1)//4,case['step']*(1.,-1.,.5,-.5)[(state-1)%4]

def _context(case,state):
    D,N=tuple(case['incident']),tuple(case['oriented_ng']);axis,h=_state_amount(case,state)
    if axis is None:return _world_inputs(D,N)[1:]
    dD=case['dincident'][axis];dN=case['dnormal'][axis]
    # A genuinely constant input map reuses its exact canonical centre. This
    # exception never applies to a nonzero tiny tangent that rounded away.
    if not any(dD) and not any(dN):return _world_inputs(D,N)[1:]
    D0,N0=_unit(D),_unit(N)
    return _world_inputs(_unit(tuple(x+h*d for x,d in zip(D0,dD))),
                         _unit(tuple(x+h*d for x,d in zip(N0,dN))))[1:]

def _cpu_states(case):
    out=[]
    for state in range(_STATES):
        frame,wo=_context(case,state)
        a=sample_dielectric_world_latent(frame,wo,case['roughness'],case['eta_i'],case['eta_t'],tuple(case['uniforms']))
        out.append(dict(wi=a.wi_world or (0.,0.,0.),m=a.micro_normal_world or (0.,0.,0.),
            event={'null':0,'reflection':1,'transmission':2}[a.event],delta=a.delta,valid=a.valid,supported=a.supported,
            chart=0 if frame[2][2]<0 else 1,pole=wo[0]==0 and wo[1]==0))
    return out

def _classify(states,case):
    centre=states[0]
    if not centre['supported']:return dict(stable=False,reason='central_numerical_unsupported')
    if not centre['valid']:return dict(stable=False,reason='central_model_null')
    if len({s['chart'] for s in states})!=1:return dict(stable=False,reason='duff_frame_chart_change')
    if case['roughness']!=0 and case['eta_i']!=case['eta_t']:
        if any(s['pole'] for s in states) and not all(s['pole'] for s in states):
            return dict(stable=False,reason='vndf_normal_incidence_chart')
    if any(not s['supported'] for s in states):return dict(stable=False,reason='perturbed_numerical_unsupported')
    if any(not s['valid'] or (s['event'],s['delta'])!=(centre['event'],centre['delta']) for s in states):
        return dict(stable=False,reason='branch_or_null_change')
    derivatives=[];errors=[]
    for start in (1,5):
        plus,minus,halfplus,halfminus=states[start:start+4]
        for field in ('wi','m'):
            full=tuple((a-b)/(2*case['step']) for a,b in zip(plus[field],minus[field]))
            half=tuple((a-b)/case['step'] for a,b in zip(halfplus[field],halfminus[field]))
            derivatives.append(half);errors.append(math.dist(full,half))
    stable=all(e<=case['convergence']['atol']+case['convergence']['rtol']*_norm(d) for d,e in zip(derivatives,errors))
    return dict(stable=stable,reason=None if stable else 'finite_difference_not_converged',
                derivatives=derivatives if stable else None,errors=errors)

def _rounding_state(case,state,mode):
    """Independent CPU rounding envelope: naive/fsum/FMA expression variants.

    Same mathematical VNDF/optics; this is not another BSDF/energy oracle.
    Compute bounds before any GPU execution. Inputs and all thresholds remain
    frozen even if a future GPU falls outside this finite CPU envelope.
    """
    def addmul(a,b,c):return _fma(a,b,c) if mode=='fma' else a*b+c
    def dot(a,b):
        p=[x*y for x,y in zip(a,b)]
        if mode=='fsum':return math.fsum(p)
        if mode=='fma':
            v=0.
            for x,y in reversed(tuple(zip(a,b))):v=_fma(x,y,v)
            return v
        return sum(p)
    def unit(v):
        length=math.sqrt(dot(v,v));return tuple(x/length for x in v)
    def frame(normal):
        x,y,z=normal;s=-1. if z<0 else 1.;a=-1/(s+z);b=x*y*a
        return ((addmul(s*x*x,a,1),s*b,-s*x),(b,addmul(y*y,a,s),-y),(x,y,z))
    D0,N0=tuple(case['incident']),tuple(case['oriented_ng']);axis,h=_state_amount(case,state)
    if axis is None or (not any(case['dincident'][axis]) and not any(case['dnormal'][axis])):
        f=frame(unit(N0));D=unit(D0)
        c=(D0[1]*N0[2]-D0[2]*N0[1],D0[2]*N0[0]-D0[0]*N0[2],D0[0]*N0[1]-D0[1]*N0[0])
        wo=(0.,0.,1.) if not any(c) and dot(D0,N0)<0 else unit(tuple(-dot(D,a) for a in f))
    else:
        Dbase,Nbase=unit(D0),unit(N0)
        rawD=tuple(addmul(h,d,x) for x,d in zip(Dbase,case['dincident'][axis]))
        rawN=tuple(addmul(h,d,x) for x,d in zip(Nbase,case['dnormal'][axis]))
        D,N=unit(rawD),unit(rawN);f=frame(N)
        wo=(0.,0.,1.) if all(x==-y for x,y in zip(rawD,rawN)) else unit(tuple(-dot(D,a) for a in f))
    r=case['roughness'];ni,nt=case['eta_i'],case['eta_t'];u,v,branch=case['uniforms']
    if wo[2]==0:return dict(wi=(0.,)*3,m=(0.,)*3,event=0,valid=False,delta=False,supported=True)
    delta=r==0 or ni==nt;m=(0.,0.,1.)
    if not delta:
        alpha=r*r;view=unit((alpha*wo[0],alpha*wo[1],wo[2]));xy=math.hypot(*view[:2])
        t1=(-view[1]/xy,view[0]/xy,0.) if xy else (1.,0.,0.)
        t2=(view[1]*t1[2]-view[2]*t1[1],view[2]*t1[0]-view[0]*t1[2],view[0]*t1[1]-view[1]*t1[0])
        quarter=math.floor(4*v+.5);x=(v-.25*quarter)*(2*math.pi);z=x*x
        s=1/355687428096000
        for c in (-1/1307674368000,1/6227020800,-1/39916800,1/362880,-1/5040,1/120,-1/6):s=addmul(z,s,c)
        s=x*addmul(z,s,1);c=1/20922789888000
        for a in (-1/87178291200,1/479001600,-1/3628800,1/40320,-1/720,1/24,-.5):c=addmul(z,c,a)
        c=addmul(z,c,1);c,s=((c,s),(-s,c),(-c,-s),(s,-c))[quarter&3]
        radius=math.sqrt(u);x,y=radius*c,radius*s;fraction=.5*(1+view[2])
        y=addmul(fraction,y,(1-fraction)*math.sqrt(max(0.,1-x*x)))
        z=math.sqrt(max(0.,1-x*x-y*y if mode=='naive' else 1-dot((x,y),(x,y))))
        hemi=tuple(dot((x,y,z),(t1[i],t2[i],view[i])) for i in range(3));m=unit((alpha*hemi[0],alpha*hemi[1],hemi[2]))
    om=min(1.,max(0.,dot(wo,m)))
    if ni==nt:F=0.;ct=om
    else:
        sinT=(ni/nt)*math.sqrt(max(0.,(1-om)*(1+om)))
        if sinT>=1:F=1.;ct=0.
        else:
            ct=math.sqrt(max(0.,(1-sinT)*(1+sinT)));scale=max(ni,nt);i,t=ni/scale,nt/scale
            rs=(i*om-t*ct)/(i*om+t*ct);rp=(t*om-i*ct)/(t*om+i*ct);F=.5*(rs*rs+rp*rp)
    reflected=branch<F
    wi=(unit(tuple(addmul(2*om,m[i],-wo[i]) for i in range(3))) if reflected else
        tuple(-x for x in wo) if ni==nt else unit(tuple(addmul((ni/nt)*om-ct,m[i],-(ni/nt)*wo[i]) for i in range(3))))
    toworld=lambda a:unit(tuple(dot(a,(f[0][i],f[1][i],f[2][i])) for i in range(3)))
    micro=toworld(m)
    if (wi[2]<=0 if reflected else wi[2]>=0):return dict(wi=(0.,)*3,m=micro,event=0,delta=False,valid=False,supported=True)
    return dict(wi=toworld(wi),m=micro,event=1 if reflected else 2,delta=delta,valid=True,supported=True)

def _calibrate(case):
    states=_cpu_states(case);spread=dict(wi=0.,m=0.);consistent=True
    for state,expected in enumerate(states):
        for mode in ('naive','fsum','fma'):
            a=_rounding_state(case,state,mode)
            consistent&=(a['event'],a['valid'])==(expected['event'],expected['valid'])
            for field in spread:spread[field]=max(spread[field],max(abs(x-y) for x,y in zip(a[field],expected[field])))
    if not consistent:raise AssertionError('CPU rounding variants disagree on branch/null: '+case['name'])
    bound={k:max(2.**-40,16*v) for k,v in spread.items()}
    return dict(cpu_expression_spread=spread,vector_abs=bound,
        derivative_abs={k:4*v/case['step']+2.**-36 for k,v in bound.items()},
        rule='max(2^-40,16*preGPU CPU naive/fsum/FMA max component spread); derivative4*vectorbound/h+2^-36')


def _decode64(modes):
    import numpy as np
    chunks=np.asarray(modes)
    if not np.isfinite(chunks).all() or np.any(chunks<0) or np.any(chunks>65535) or np.any(chunks!=np.floor(chunks)):
        raise AssertionError('binary64 uint16 transport corrupted')
    bits=np.zeros(chunks.shape[1:],dtype='<u8')
    for lane in range(4):bits|=chunks[lane].astype('<u8')<<np.uint64(16*lane)
    return bits.view('<f8')


class LatentConformancePreparationCPU(unittest.TestCase):
    def test_python311_fma_fallback_keeps_single_rounding(self):
        a,b=1+2.**-27,1-2.**-27
        self.assertEqual(a*b-1,0.)
        self.assertEqual(_fraction_fma(a,b,-1.),-2.**-54)
        self.assertEqual(_fma(a,b,-1.),-2.**-54)

    def test_fixed_f32_packets_and_predeclared_cpu_precision(self):
        data=json.loads(_FIXTURES.read_text(encoding='utf-8'))
        self.assertEqual(data['gpu_execution'],'not performed during preparation')
        self.assertGreaterEqual(len(data['fixtures']),12)
        for case in data['fixtures']:
            for vector in (case['incident'],case['oriented_ng'],*case['dincident'],*case['dnormal'],case['uniforms']):
                self.assertEqual(list(map(_f32,vector)),vector,case['name'])
            for name in ('roughness','eta_i','eta_t','step'):self.assertEqual(_f32(case[name]),case[name])
            actual=_calibrate(case)
            for field in ('wi','m'):
                self.assertAlmostEqual(actual['vector_abs'][field]/case['tolerance']['vector_abs'][field],1.,delta=1e-12)
            states=_cpu_states(case);status=_classify(states,case)
            self.assertEqual((status['stable'],status['reason']),(case['expected_status']['stable'],case['expected_status']['reason']))
            oracle=world_fixed_uniform_differentials(tuple(case['incident']),tuple(case['oriented_ng']),
                *(tuple(v) for v in case['dincident']),*(tuple(v) for v in case['dnormal']),
                case['roughness'],case['eta_i'],case['eta_t'],tuple(case['uniforms'][:2]),case['uniforms'][2],
                step=case['step'],atol=case['convergence']['atol'],rtol=case['convergence']['rtol'])
            self.assertEqual((status['stable'],status['reason']),(oracle.stable,oracle.reason),case['name'])
            if status['stable']:
                for index,(actual,reference) in enumerate(zip(status['derivatives'],(oracle.dwi_dx,oracle.dm_dx,oracle.dwi_dy,oracle.dm_dy))):
                    self.assertLessEqual(math.dist(actual,reference),2*case['tolerance']['derivative_abs']['wi' if index%2==0 else 'm'])

    def test_binary64_lane_decode_is_bit_exact_including_negative_zero(self):
        import numpy as np
        values=np.asarray(((math.pi,-0.,-1.5),(1e-300,1.,-math.e)),dtype='<f8');bits=values.view('<u8')
        lanes=np.stack([((bits>>np.uint64(16*k))&65535).astype('<f4') for k in range(4)])
        np.testing.assert_array_equal(_decode64(lanes).view('<u8'),bits)


_WRAPPER=r'''
void main(){
    if(u.counts.z==0u){productionMain();return;}
    forwardDepth=0.0;instanceId=0u;valid=0u;
    uint pixel=uint(gl_FragCoord.x),packet=pixel/9u,state=pixel%9u,base=assets.meshes[scene.instances[0].binding.x].range.x+27u*packet;
    vec3 optical=geometry.vertices[base].position.xyz,uniforms=geometry.vertices[base+3u].position.xyz;
    vec3 D0=geometry.vertices[base+6u].position.xyz,N0=geometry.vertices[base+9u].position.xyz;
    vec3 dDx=geometry.vertices[base+12u].position.xyz,dDy=geometry.vertices[base+15u].position.xyz;
    vec3 dNx=geometry.vertices[base+18u].position.xyz,dNy=geometry.vertices[base+21u].position.xyz;
    double h=double(geometry.vertices[base+24u].position.x);
    dmat3 frame=dmfWorldFrame(normalize(dvec3(N0)));dvec3 wo=dmfWorldOutgoing(D0,N0,frame);
    if(state!=0u){
        uint axis=(state-1u)/4u,which=(state-1u)%4u;
        dvec3 dD=dvec3(axis==0u?dDx:dDy),dN=dvec3(axis==0u?dNx:dNy);
        if(any(notEqual(dD,dvec3(0.0lf)))||any(notEqual(dN,dvec3(0.0lf)))){
            double amount=h*(which==0u?1.0lf:(which==1u?-1.0lf:(which==2u?.5lf:-.5lf)));
            dvec3 rawD=normalize(dvec3(D0))+amount*dD,rawN=normalize(dvec3(N0))+amount*dN;
            dvec3 D=normalize(rawD),N=normalize(rawN);frame=dmfWorldFrame(N);
            wo=all(equal(rawD,-rawN))?dvec3(0.0lf,0.0lf,1.0lf):normalize(transpose(frame)*(-D));
        }
    }
    DmfLatentSample value=dmfSampleWorldLatent(frame,wo,double(optical.z),double(optical.x),double(optical.y),dvec3(uniforms),true);
    dielectricGuidesBeginPixel();dielectricGuidesBeginPath(1.0);dielectricGuidesOutcome(0u);
    dielectricGuidesCommitPixel(1.0,float(uint(u.options.w)));
    uint mode=uint(u.options.w);
    if(mode==8u){
        uint flags=value.event|(value.delta?4u:0u)|(value.valid?8u:0u)|(value.supported?16u:0u);
        rgb=vec4(float(flags),frame[2].z<0.0lf?0.0:1.0,wo.x==0.0lf&&wo.y==0.0lf?1.0:0.0,1.0);return;
    }
    dvec3 vector=mode<4u?value.wiWorld:value.mWorld;uint lane=mode%4u;
    uvec2 x=unpackDouble2x32(vector.x),y=unpackDouble2x32(vector.y),z=unpackDouble2x32(vector.z);
    uint word=lane/2u,shift=(lane%2u)*16u;
    rgb=vec4(float((x[word]>>shift)&65535u),float((y[word]>>shift)&65535u),float((z[word]>>shift)&65535u),1.0);
}
'''


def _packet_mesh(path,cases):
    vertices=[]
    for c in cases:
        fields=[(c['eta_i'],c['eta_t'],c['roughness']),c['uniforms'],c['incident'],c['oriented_ng'],
                *c['dincident'],*c['dnormal'],(c['step'],0.,0.)]
        for value in fields:vertices.extend((value,(-10.,-11.,-12.),(13.,14.,15.)))
    positions=struct.pack('<'+str(3*len(vertices))+'f',*(v for p in vertices for v in p))
    normals=struct.pack('<'+str(3*len(vertices))+'f',*((0.,0.,1.)*len(vertices)))
    indices=struct.pack('<'+str(len(vertices))+'H',*range(len(vertices)));raw=positions+normals+indices
    doc=dict(asset={'version':'2.0'},scene=0,scenes=[{'nodes':[0]}],nodes=[{'mesh':0}],
        meshes=[{'primitives':[{'attributes':{'POSITION':0,'NORMAL':1},'indices':2,'mode':4}]}],
        buffers=[{'byteLength':len(raw),'uri':'data:application/octet-stream;base64,'+base64.b64encode(raw).decode()}],
        bufferViews=[{'buffer':0,'byteOffset':0,'byteLength':len(positions)},
            {'buffer':0,'byteOffset':len(positions),'byteLength':len(normals)},
            {'buffer':0,'byteOffset':len(positions)+len(normals),'byteLength':len(indices)}],
        accessors=[{'bufferView':0,'componentType':5126,'count':len(vertices),'type':'VEC3',
            'min':[min(v[i] for v in vertices) for i in range(3)],'max':[max(v[i] for v in vertices) for i in range(3)]},
            {'bufferView':1,'componentType':5126,'count':len(vertices),'type':'VEC3'},
            {'bufferView':2,'componentType':5123,'count':len(vertices),'type':'SCALAR'}])
    path.write_text(json.dumps(doc),encoding='utf-8')


@unittest.skipUnless(os.environ.get('PHYMEO_NATIVE_GGX_LATENT_GPU')=='1','explicit latent GPU queue authorization required')
class NativeMicrofacetLatentConformance(unittest.TestCase):
    def test_binary64_latent_states_and_same_uniform_derivatives(self):
        import numpy as np
        from phymeo_rendering.assets import Mesh,Material
        from phymeo_rendering.backends.native import NativeBackend
        from phymeo_rendering.cameras import Camera
        from phymeo_rendering.outputs import Channel
        from phymeo_rendering.pipeline import CaptureRequest,RenderPath
        from phymeo_rendering.scene import VisualScene,Instance,NodePose,Pose,SceneFrame,FrameKey
        from phymeo_rendering.studio import StudioLighting
        data=json.loads(_FIXTURES.read_text(encoding='utf-8'));cases=data['fixtures'];width=len(cases)*_STATES
        output=Path(os.environ['PHYMEO_NATIVE_GGX_LATENT_OUTPUT']);output.mkdir(parents=True,exist_ok=False)
        lib=Path(os.environ['PHYMEO_NATIVE_GGX_DLL']);source=Path(os.environ['PHYMEO_NATIVE_GGX_PROBE_SOURCE'])
        bundle=output/'bundle';bundle.mkdir()
        for name in ('resident_rayquery.vert.spv', 'resident_rayquery_dielectric_ggx.frag.spv', 'resident_sky.vert.spv', 'resident_linear.comp.spv'):
            shutil.copyfile(lib.parent/name,bundle/name)
        shader=(source/'resident.frag').read_text().replace('void main()','void productionMain()')+_WRAPPER
        wrapper=output/'latent_conformance.frag';wrapper.write_text(shader,encoding='utf-8')
        command=[os.environ['PHYMEO_GLSLANG'],'-V','--target-env','vulkan1.2','--glsl-version','460',
            '-DPR_RESIDENT_RAY_QUERY=1','-DPR_RESIDENT_LINEAR=1','-DPR_RESIDENT_DIELECTRIC=1',
            '-DPR_RESIDENT_GGX=1','-DPR_DIELECTRIC_CAMERA_PASS=1',f'-I{source}',str(wrapper),'-o',str(bundle/'resident_rayquery_dielectric_ggx_camera.frag.spv')]
        compiled=subprocess.run(command,capture_output=True,text=True)
        (output/'compile.log').write_text(compiled.stdout+compiled.stderr,encoding='utf-8')
        self.assertEqual(compiled.returncode,0,compiled.stdout+compiled.stderr)
        mesh=output/'latent-input-packets.gltf';_packet_mesh(mesh,cases)
        (output/'actual-fixtures.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
        scene=VisualScene('latent-math',(Mesh('packets',str(mesh)),),(Material('data',(1.,1.,1.),0.,1.),),(Instance(1,'packets','data','packets'),))
        key=FrameKey(scene.key,'world',0,0,0,'authored');frame=SceneFrame(key,0.,(NodePose('packets',Pose()),))
        raw_hashes=[];errors=[];closed=None;metrics=[];math_passed=False;owner=None
        try:
            owner=NativeBackend(library_path=lib,shader_directory=bundle,device_index=int(os.environ.get('PHYMEO_NATIVE_GGX_DEVICE_INDEX','1')),
                resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='ggx',
                dielectric_camera_samples=1,dielectric_samples=1,dielectric_max_events=2,dielectric_accumulation=True,
                dielectric_guides=True,validation=True,studio=StudioLighting(environment_radiance=0.,panel_strength=0.)).open_scene(scene)
            camera=Camera('latent-probe',key,Pose(),width,1,width,1,width/2,.5,.01,20.)
            batches=[]
            for mode in range(9):
                owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,(Channel.RGB,)))
                raw=owner.read_linear_batch()['data'];(output/f'raw-mode-{mode}.rgba32f').write_bytes(raw)
                raw_hashes.append(hashlib.sha256(raw).hexdigest());batches.append(np.frombuffer(raw,'<f4').reshape(len(cases),_STATES,4).copy())
            wi=_decode64(np.stack([a[:,:,:3] for a in batches[:4]]))
            micro=_decode64(np.stack([a[:,:,:3] for a in batches[4:8]]))
            for i,case in enumerate(cases):
                expected=_cpu_states(case);actual=[];tol=case['tolerance']
                for state in range(_STATES):
                    flag=int(batches[8][i,state,0]);a=dict(wi=wi[i,state].tolist(),m=micro[i,state].tolist(),
                        event=flag&3,delta=bool(flag&4),valid=bool(flag&8),supported=bool(flag&16),
                        chart=int(batches[8][i,state,1]),pole=bool(batches[8][i,state,2]));actual.append(a)
                    for name in ('event','delta','valid','supported','chart','pole'):
                        self.assertEqual(a[name],expected[state][name],(case['name'],state,name,a,expected[state]))
                    for name in ('wi','m'):
                        np.testing.assert_allclose(a[name],expected[state][name],atol=tol['vector_abs'][name],rtol=0,
                            err_msg=str((case['name'],state,name,tol)))
                expected_status=_classify(expected,case);actual_status=_classify(actual,case)
                self.assertEqual((actual_status['stable'],actual_status['reason']),(expected_status['stable'],expected_status['reason']),case['name'])
                if expected_status['stable']:
                    for index,(a,b) in enumerate(zip(actual_status['derivatives'],expected_status['derivatives'])):
                        field='wi' if index%2==0 else 'm'
                        np.testing.assert_allclose(a,b,rtol=0,atol=tol['derivative_abs'][field],err_msg=str((case['name'],index)))
                metrics.append(dict(name=case['name'],actual=actual,expected=expected,status=actual_status,
                    max_direction_error=max(np.max(abs(wi[i,s]-expected[s]['wi'])) for s in range(_STATES)),
                    max_micro_normal_error=max(np.max(abs(micro[i,s]-expected[s]['m'])) for s in range(_STATES))))
            math_passed=True
        except BaseException as exc:errors.append(repr(exc));raise
        finally:
            had_error=bool(errors);teardown_error=None
            try:
                if owner is not None:
                    owner.close();closed=owner.diagnostics()['device']
                    self.assertEqual(closed['validation_errors'],0);self.assertEqual(closed['validation_warnings'],0)
                    self.assertEqual([closed[n] for n in ('live_contexts','live_frames','live_resources')],[0,0,0])
                    telemetry=closed['resident_telemetry'];self.assertEqual(telemetry['allocation_count'],telemetry['free_count'])
                    self.assertEqual(telemetry['device_local_bytes_current'],0);self.assertEqual(telemetry['host_visible_bytes_current'],0)
            except BaseException as exc:
                teardown_error=exc;errors.append('teardown: '+repr(exc))
            (output/'actual-comparison.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
            receipt=dict(schema='phymeo-microfacet-latent-device-v1',gpu_executed=True,passed=math_passed and not errors,scope=__doc__,
                fixture_count=len(cases),states_per_fixture=_STATES,raw_modes=9,
                fixture_sha256=hashlib.sha256(_FIXTURES.read_bytes()).hexdigest(),
                wrapper_sha256=hashlib.sha256(wrapper.read_bytes()).hexdigest(),
                fragment_sha256=hashlib.sha256((bundle/'resident_rayquery_dielectric_ggx_camera.frag.spv').read_bytes()).hexdigest(),
                pure_module_sha256=hashlib.sha256((source/'resident_dielectric_microfacet.glsl').read_bytes()).hexdigest(),
                binary64_wire='four uint16 words/component via unpackDouble2x32, exactly representable raw FP32 integer lanes',
                derivative_scope='CPU finite differences of exact GPU PRECAST states, not production footprint propagation',
                command=command,raw_sha256=raw_hashes,errors=errors,closed=closed)
            (output/'receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
            if teardown_error is not None and not had_error:raise teardown_error


if __name__=='__main__':unittest.main()
