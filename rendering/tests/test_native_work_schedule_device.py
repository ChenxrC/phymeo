"""Actual small-image monolithic/tiled equivalence; never retries full-size work."""
from dataclasses import replace
import os,unittest,json
from pathlib import Path
import test_native_microfacet_device as helper_module
from phymeo_rendering.assets import DielectricMaterial
from phymeo_rendering.backends import UnsupportedRequestError
from phymeo_rendering.outputs import Channel

def last_tile_failure_wrapper(source):
    """Synthetic transaction test: all production functions run unchanged first."""
    if source.count('void main()')!=2 or source.count('residentDielectricCameraRadiance();')!=1:
        raise ValueError('unexpected production entrypoint shape')
    return source.replace('void main()', 'void productionMain()')+r'''
// Test instrumentation only, never a product fault-injection API. Logical
// batch zero is untouched. Only three pixels of the LAST absolute scissor
// of 35x33/tile32 fail after their original complete camera transport.
void main(){
    productionMain();
    if(u.options.w==1.0 && gl_FragCoord.x>=32.0 && gl_FragCoord.y>=32.0)
        dielectricFail(2048u);
}
'''

@unittest.skipUnless(os.environ.get('PHYMEO_NATIVE_WORK_SCHEDULE_DLL'),'explicit bounded-work GPU slot')
class NativeWorkScheduleDevice(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch
        self.env=patch.dict(os.environ,{'PHYMEO_NATIVE_GGX_DLL':os.environ['PHYMEO_NATIVE_WORK_SCHEDULE_DLL']})
        self.env.start();self.addCleanup(self.env.stop)
        self.receipts=[];self.addCleanup(self.save_receipt)
        self.h=helper_module.NativeMicrofacetDevice(methodName='runTest');self.h.setUp();self.addCleanup(self.h.doCleanups)
    def save_receipt(self):
        folder=os.environ.get('PHYMEO_NATIVE_WORK_SCHEDULE_OUTPUT')
        if folder:
            root=Path(folder);root.mkdir(parents=True,exist_ok=True)
            owners=[x.diagnostics()['device'] for x in self.h.owners]
            (root/(self._testMethodName+'.json')).write_text(json.dumps(dict(test=self.id(),captures=self.receipts,owners_after_cleanup=owners),indent=2),encoding='utf-8')
    def fixture(self,w=65,h=35):
        scene=helper_module.fixture.slab_scene(self.h.root/'tiled')
        scene=replace(scene,materials=tuple(replace(m,roughness=.3) if isinstance(m,DielectricMaterial) else m for m in scene.materials))
        frame,camera=helper_module.fixture.exposure(scene,width=w,height=h);return scene,frame,camera
    def compare(self,w,h,size,batches=2,filtering='legacy'):
        scene,frame,camera=self.fixture(w,h)
        a=self.h.open(scene,dielectric_tile_size=0,texture_filtering=filtering)
        b=self.h.open(scene,dielectric_tile_size=size,texture_filtering=filtering)
        for i in range(batches):
            self.assertEqual(self.h.shot(a,frame,camera),self.h.shot(b,frame,camera))
            for read in ('read_linear_batch','read_linear_mean','read_denoising_guides'):
                self.assertEqual(getattr(a,read)()['data'],getattr(b,read)()['data'])
            ad=a.diagnostics()['device'];bd=b.diagnostics()['device'];q=bd['resident_work_schedule_info']
            self.receipts.append(dict(batch=i,monolithic=ad,tiled=bd,width=w,height=h,byte_equal=True))
            n=((w+size-1)//size)*((h+size-1)//size)
            self.assertEqual((q['tiles_planned'],q['tiles_completed'],q['submissions_last']),(n,n,n+2))
            self.assertEqual((q['valid'],q['rgb_attempts'],q['rgb_successes'],q['phase']),(1,i+1,i+1,'complete'))
            self.assertLessEqual(q['gpu_max_chunk_ns_last'],q['gpu_total_ns_last'])
            self.assertEqual(q['timestamp_samples_last'],n+2)
            for key in ('paths','ray_queries','boundary_events','shadow_queries','reflections','transmissions','tir'):
                self.assertEqual(ad['resident_dielectric_info'][key],bd['resident_dielectric_info'][key],key)
        previous=b.read_linear_mean()['data'];q=b.diagnostics()['device']['resident_work_schedule_info']
        self.h.shot(b,frame,camera,channels=(Channel.FORWARD_DEPTH,Channel.INSTANCE_ID,Channel.VALID))
        self.assertEqual(previous,b.read_linear_mean()['data']);self.assertEqual(q,b.diagnostics()['device']['resident_work_schedule_info'])
    def test_odd_extent_multiple_tiles_byte_exact_every_output(self):self.compare(65,35,32,batches=3)
    def test_eight_independent_batches_and_reset_keep_one_exposure_per_batch(self):
        scene,frame,camera=self.fixture(35,33)
        a=self.h.open(scene,dielectric_tile_size=0);b=self.h.open(scene,dielectric_tile_size=32)
        first=None
        for i in range(8):
            self.assertEqual(self.h.shot(a,frame,camera),self.h.shot(b,frame,camera))
            for method in ('read_linear_batch','read_linear_mean','read_denoising_guides'):
                self.assertEqual(getattr(a,method)()['data'],getattr(b,method)()['data'])
            if i==0:first=b.read_linear_batch()['data']
            self.assertEqual(b.read_linear_mean()['batches'],i+1)
        a.reset_accumulation();b.reset_accumulation()
        self.assertEqual(self.h.shot(a,frame,camera),self.h.shot(b,frame,camera))
        self.assertEqual(first,b.read_linear_batch()['data']);self.assertEqual(b.read_linear_mean()['batches'],1)
        self.assertEqual(a.read_denoising_guides()['data'],b.read_denoising_guides()['data'])
        self.receipts.append(dict(eight_batches_and_reset_byte_equal=True,monolithic=a.diagnostics()['device'],tiled=b.diagnostics()['device']))
    def test_one_tile_byte_exact(self):self.compare(17,13,64)
    def test_one_pixel_and_partial_edge_tiles(self):
        self.compare(1,1,32,batches=1);self.compare(1,65,32,batches=1)
    def test_full_footprint_GGX_guide64_and_joint_nodes_byte_exact(self):self.compare(35,33,32,filtering='footprint')
    def test_strict_failure_rejects_all_histories_after_tiled_success(self):
        scene,frame,camera=self.fixture(35,33);owner=self.h.open(scene,dielectric_tile_size=32)
        self.h.shot(owner,frame,camera);self.assertEqual(owner.read_linear_mean()['batches'],1)
        # True unsupported initial medium: change camera to the slab interior.
        bad=replace(camera,world_pose=replace(camera.world_pose,position_m=(0.,0.,-1.25)))
        with self.assertRaises(RuntimeError):self.h.shot(owner,frame,bad)
        with self.assertRaises(UnsupportedRequestError):owner.read_linear_mean()
        with self.assertRaises(UnsupportedRequestError):owner.read_denoising_guides()
        d=owner.diagnostics()['device'];self.receipts.append(dict(expected_rejection=True,device=d));self.assertEqual(d['resident_work_schedule_info']['valid'],0)
        self.assertEqual(d['resident_dielectric_guides_info']['valid'],0)

    def test_synthetic_last_tile_second_batch_rejects_entire_exposure(self):
        import hashlib,shutil,subprocess
        from phymeo_rendering.backends._native_work_schedule import tile_rectangles
        repo=Path(__file__).parents[2]
        source=Path(os.environ.get('PHYMEO_NATIVE_WORK_SCHEDULE_SOURCE',repo/'rendering/src/phymeo_rendering/backends/_shaders'))
        compiler=Path(os.environ.get('PHYMEO_NATIVE_WORK_SCHEDULE_GLSLANG',repo/'artifacts/rendering/g3-table/toolchain/glslang-16.6.0-windows-x86_64-release/bin/glslang.exe'))
        self.assertTrue(compiler.is_file(),'mandatory explicit compiler for synthetic last-tile instrumentation')
        includes=self.h.root/'inc';includes.mkdir()
        source_hashes={}
        for path in source.iterdir():
            if path.is_file():
                shutil.copyfile(path,includes/path.name);source_hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        lib=Path(os.environ['PHYMEO_NATIVE_WORK_SCHEDULE_DLL']);bundle=self.h.root/'probe-bundle';bundle.mkdir()
        for path in lib.parent.glob('*.spv'):shutil.copyfile(path,bundle/path.name)
        original=(includes/'resident.frag').read_text(encoding='utf-8')
        wrapper=last_tile_failure_wrapper(original);fragment=self.h.root/'late-tile.frag';fragment.write_text(wrapper,encoding='utf-8')
        output=bundle/'resident_rayquery_dielectric_ggx_camera.frag.spv'
        command=[str(compiler),'-V','--target-env','vulkan1.2','--glsl-version','460',
            '-DPR_RESIDENT_RAY_QUERY=1','-DPR_RESIDENT_LINEAR=1','-DPR_RESIDENT_DIELECTRIC=1','-DPR_RESIDENT_GGX=1',
            '-DPR_DIELECTRIC_CAMERA_PASS=1','-I'+str(includes),str(fragment),'-o',str(output)]
        compiled=subprocess.run(command,capture_output=True,text=True)
        evidence=dict(synthetic_transaction_failure=True,compiler_sha256=hashlib.sha256(compiler.read_bytes()).hexdigest(),
            command=command,include_sha256=source_hashes,original_sha256=hashlib.sha256(original.encode()).hexdigest(),
            wrapper_sha256=hashlib.sha256(fragment.read_bytes()).hexdigest(),compile_exit=compiled.returncode,
            injection='after productionMain, batch_index1 and global x>=32,y>=32 only; never an optical correctness oracle',
            planned_scissors=tile_rectangles(35,33,32))
        root=os.environ.get('PHYMEO_NATIVE_WORK_SCHEDULE_OUTPUT')
        if root:
            folder=Path(root)/'last-tile-instrumentation';folder.mkdir(parents=True,exist_ok=False)
            (folder/'compile.log').write_text(compiled.stdout+compiled.stderr,encoding='utf-8')
            shutil.copyfile(fragment,folder/fragment.name)
            if output.exists():shutil.copyfile(output,folder/output.name)
            (folder/'compile-receipt.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
        self.assertEqual(compiled.returncode,0,compiled.stdout+compiled.stderr)
        evidence['instrumented_spirv_sha256']=hashlib.sha256(output.read_bytes()).hexdigest()
        scene,frame,camera=self.fixture(35,33)
        owner=self.h.open(scene,dielectric_tile_size=32,shader_directory=bundle)
        self.h.shot(owner,frame,camera)
        for method in ('read_linear_batch','read_linear_mean','read_denoising_guides'):self.assertTrue(getattr(owner,method)()['data'])
        first=owner.diagnostics()['device'];self.assertEqual(first['resident_work_schedule_info']['rgb_successes'],1)
        with self.assertRaisesRegex(RuntimeError,'dielectric transport failed'):self.h.shot(owner,frame,camera)
        d=owner.diagnostics()['device'];q=d['resident_work_schedule_info']
        self.assertEqual((q['tiles_planned'],q['tiles_completed'],q['submissions_last'],q['submissions_total']),(4,4,6,12))
        self.assertEqual((q['rgb_attempts'],q['rgb_successes'],q['valid'],q['phase']),(2,1,0,'finish'))
        self.assertEqual(d['resident_dielectric_info']['fatal_flags'],2048)
        self.assertEqual(d['resident_dielectric_guides_info']['valid'],0)
        for method in ('read_linear_batch','read_linear_mean','read_denoising_guides'):
            with self.assertRaises(UnsupportedRequestError):getattr(owner,method)()
        self.receipts.append(dict(instrumentation=evidence,first_success=first,last_tile_failed=d,
            previous_raw_mean_guides_all_refused=True,second_exposure_published=False))

    def test_sixteen_pixel_tiles_preserve_all_packets_counts_and_sensor_history(self):
        # Rough slab control only. Full-normal/cache pressure is a separate test.
        import copy,hashlib
        groups=('resident_dielectric_info','resident_dielectric_shadow_precision_info',
            'resident_dielectric_main_precision_info','resident_dielectric_microfacet_info','resident_footprint_info')
        def valid_counts(device):
            result={}
            for group in groups:
                value=device.get(group);self.assertIsInstance(value,dict,group)
                if group=='resident_dielectric_info':
                    self.assertEqual(value.get('fatal_flags'),0)
                    self.assertIs(value.get('counters_valid'),True);self.assertIs(value.get('counter_overflow'),False)
                elif group=='resident_footprint_info':
                    self.assertEqual(value.get('valid'),1);self.assertEqual(value.get('fatal_flags'),0)
                    self.assertIs(value.get('counters_valid'),True);self.assertIs(value.get('counter_overflow'),False)
                else:
                    for key in ('supported','enabled','valid'):self.assertEqual(value.get(key),1,(group,key))
                    if group=='resident_dielectric_microfacet_info':self.assertEqual(value.get('numerical_failure'),0)
                    else:self.assertEqual(value.get('error_flags'),0)
                result[group]=copy.deepcopy(value)
            return result
        def packet(owner,planes):
            raw=owner.read_linear_batch();mean=owner.read_linear_mean()
            rg=owner.read_denoising_guides(accumulated=False);mg=owner.read_denoising_guides(accumulated=True)
            self.h.guide64(rg);self.h.guide64(mg)
            return dict(planes=planes,raw=raw['data'],mean=mean['data'],raw_guides=rg['data'],mean_guides=mg['data'])
        def hashes(value):
            return dict(**{key:hashlib.sha256(data).hexdigest() for key,data in value.items() if key!='planes'},
                planes={str(key):hashlib.sha256(data).hexdigest() for key,data in value['planes'].items()})
        scene,frame,camera=self.fixture(35,33)
        a=self.h.open(scene,dielectric_tile_size=0,texture_filtering='footprint')
        b=self.h.open(scene,dielectric_tile_size=16,texture_filtering='footprint')
        latest=None
        for batch in range(8):
            ap=packet(a,self.h.shot(a,frame,camera));bp=packet(b,self.h.shot(b,frame,camera))
            self.assertEqual(set(ap['planes']),set(Channel));self.assertEqual(set(bp['planes']),set(Channel))
            ad=a.diagnostics()['device'];bd=b.diagnostics()['device'];ac=valid_counts(ad);bc=valid_counts(bd)
            equal=ap==bp;counts_equal=ac==bc
            self.receipts.append(dict(sixteen_pixel_batch=batch,width=35,height=33,
                scope='rough slab control; not full-normal/cache admission',all_packets_byte_equal=equal,
                full_valid_count_packets_equal=counts_equal,monolithic=ad,tiled=bd,
                monolithic_packet_sha256=hashes(ap),tiled_packet_sha256=hashes(bp),
                monolithic_full_valid_counts=ac,tiled_full_valid_counts=bc))
            self.assertTrue(equal,'16px changed raw/mean/raw-guide/mean-guide or a plane')
            self.assertTrue(counts_equal,'16px changed an entire valid optical/recovery/microfacet/footprint dictionary')
            q=bd['resident_work_schedule_info']
            self.assertEqual((q['tile_size'],q['tiles_planned'],q['tiles_completed'],q['submissions_last'],q['timestamp_samples_last']),(16,9,9,11,11))
            self.assertEqual((q['valid'],q['rgb_attempts'],q['rgb_successes'],q['phase']),(1,batch+1,batch+1,'complete'))
            self.assertEqual(q['submissions_total'],11*(batch+1))
            self.assertIsNone(q['last_failed_tile']);self.assertLessEqual(q['gpu_max_chunk_ns_last'],q['gpu_total_ns_last'])
            self.assertEqual(a.read_linear_mean()['batches'],batch+1);self.assertEqual(b.read_linear_mean()['batches'],batch+1)
            latest=(ap,bp)
        schedules=[copy.deepcopy(x.diagnostics()['device']['resident_work_schedule_info']) for x in (a,b)]
        sensors=[]
        for index,owner in enumerate((a,b)):
            sensors.append(self.h.shot(owner,frame,camera,channels=(Channel.FORWARD_DEPTH,Channel.INSTANCE_ID,Channel.VALID)))
            self.assertEqual(sensors[-1],{key:latest[index]['planes'][key] for key in sensors[-1]})
            self.assertEqual(packet(owner,latest[index]['planes']),latest[index])
            self.assertEqual(owner.read_linear_mean()['batches'],8)
            self.assertEqual(owner.diagnostics()['device']['resident_work_schedule_info'],schedules[index])
        self.assertEqual(sensors[0],sensors[1])
        self.receipts.append(dict(sixteen_pixel_sensor_history_preserved=True,
            sensor_channels=[str(x) for x in sensors[0]],batches=8,monolithic=a.diagnostics()['device'],tiled=b.diagnostics()['device']))
