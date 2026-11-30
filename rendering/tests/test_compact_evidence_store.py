"""Independent public storage API tests; no artifact paths or GPU dependencies."""
import ast
import gzip
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import zlib

try:
    import numpy as np
except ImportError:
    np=None

EXAMPLES=Path(__file__).resolve().parents[1]/'examples'
sys.path.insert(0,str(EXAMPLES))
import _dielectric_b2_io as storage


def array_fixture():
    words=np.resize(np.array([0,0x80000000,1,0x80000001,0x3f800000,0x7f800000,0xff800000,0x7fc01234,0x7f800123],dtype='<u4'),48)
    return dict(raw=words.view('<f4').reshape(2,3,8),scalar=np.asarray(7,dtype='<i8'),
        mask=np.array([[True,False],[False,True]]),strided=np.arange(48,dtype='<f4').reshape(4,12)[:,::2])


class CompactStoreDefaults(unittest.TestCase):
    def test_store_is_loaded_from_this_checkout(self):
        self.assertEqual(Path(storage.__file__).resolve(),(EXAMPLES/'_dielectric_b2_io.py').resolve())

    def test_plain_and_member_gzip_bytes_match_original_serialization(self):
        values=[dict(text='中文\n\\\u0000',nested={'none':None,'number':.25}),dict(field=list(range(30)))]
        for packed in (False,True):
            with self.subTest(packed=packed),TemporaryDirectory() as folder:
                store=storage.CompactStore(folder,reserve_bytes=0,gzip_jsonl=packed)
                lines=[(json.dumps(v,separators=(',',':'))+'\n').encode('utf-8') for v in values]
                for value in values:store.append('records.jsonl',value)
                name='records.jsonl'+('.gz' if packed else '')
                expected=b''.join(gzip.compress(line,compresslevel=6,mtime=0) for line in lines) if packed else b''.join(lines)
                self.assertEqual((Path(folder)/name).read_bytes(),expected);store.close()

    def test_invalid_codec_layout_does_not_create_evidence(self):
        with TemporaryDirectory() as folder:
            for kw in (dict(npz_compression='lossy'),dict(npz_layout='X')):
                path=Path(folder)/next(iter(kw))
                with self.assertRaises(ValueError):storage.CompactStore(path,**kw)
                self.assertFalse(path.exists())

    def test_common_budget_counts_sibling_phase_before_write(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);(root/'older').mkdir();(root/'older/keep').write_bytes(b'x'*10)
            store=storage.CompactStore(root/'new',maximum_bytes=12,reserve_bytes=0,budget_root=root)
            with self.assertRaises(storage.EvidenceStorageError):store.write('overflow',b'123')
            self.assertFalse((root/'new/overflow').exists());self.assertEqual((root/'older/keep').read_bytes(),b'x'*10)
            self.assertEqual(store.check()['evidence_bytes'],10);store.close()

    def test_phase_object_and_logical_paths_stay_inside_declared_roots(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            with self.assertRaises(storage.EvidenceStorageError):storage.CompactStore(root/'outside',budget_root=root/'inside')
            self.assertFalse((root/'outside').exists())
            with self.assertRaises(storage.EvidenceStorageError):storage.CompactStore(root/'inside',object_root=root/'outside')
            store=storage.CompactStore(root/'phase',reserve_bytes=0)
            self.assertEqual(store.budget_root,(root/'phase').resolve())
            with self.assertRaises(storage.EvidenceStorageError):store.write('../escape',b'x')
            store.close()


@unittest.skipUnless(np is not None,'standard NPZ API requires optional NumPy')
class CompactStoreArchives(unittest.TestCase):
    def test_default_npz_is_original_numpy_writer_byte_exact(self):
        with TemporaryDirectory() as folder:
            values=array_fixture();values['fortran']=np.asfortranarray(np.arange(24).reshape(2,3,4))
            expected=BytesIO();np.savez_compressed(expected,**values)
            store=storage.CompactStore(folder,reserve_bytes=0);receipt=store.npz('sample.npz',**values)
            self.assertEqual(Path(receipt['path']).read_bytes(),expected.getvalue())
            self.assertEqual(set(receipt),{'path','bytes','sha256'});store.close()

    def test_standard_np_load_preserves_names_shapes_dtypes_and_all_bits(self):
        for codec in ('deflate','lzma'):
            for layout in ('C','F'):
                with self.subTest(codec=codec,layout=layout),TemporaryDirectory() as folder:
                    store=storage.CompactStore(folder,reserve_bytes=0,npz_compression=codec,npz_layout=layout)
                    values=array_fixture();receipt=store.npz('sample.npz',**values)
                    with np.load(receipt['path'],allow_pickle=False) as loaded:
                        self.assertEqual(loaded.files,list(values))
                        for name,a in values.items():
                            b=loaded[name];self.assertEqual(b.dtype,a.dtype);self.assertEqual(b.shape,a.shape)
                            self.assertEqual(b.tobytes(order='C'),a.tobytes(order='C'))
                    store.close()

    def test_shared_identical_npz_object_counted_once_across_two_phases(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);kw=dict(reserve_bytes=0,npz_compression='lzma',npz_layout='F',object_root=root/'arrays',budget_root=root)
            left=storage.CompactStore(root/'phase1',**kw);right=storage.CompactStore(root/'phase2',**kw)
            first=left.npz('seed0.npz',**array_fixture());used=left.check()['evidence_bytes'];second=right.npz('frame0.npz',**array_fixture())
            self.assertEqual(first['path'],second['path']);self.assertEqual(first['sha256'],second['sha256'])
            self.assertFalse(first['object_reused']);self.assertTrue(second['object_reused'])
            self.assertEqual((first['logical_name'],second['logical_name']),('seed0.npz','frame0.npz'))
            self.assertEqual(right.check()['evidence_bytes'],used);self.assertEqual(len(list((root/'arrays').rglob('*.npz'))),1)
            left.close();right.close()

    def test_corrupt_digest_named_object_preserved_and_reuse_rejected(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);store=storage.CompactStore(root/'phase',reserve_bytes=0,object_root=root/'objects',budget_root=root)
            first=store.npz('first.npz',**array_fixture());target=Path(first['path']);data=target.read_bytes()
            corrupted=bytes([data[0]^1])+data[1:];target.write_bytes(corrupted)
            with self.assertRaisesRegex(storage.EvidenceStorageError,'bytes do not match'):store.npz('second.npz',**array_fixture())
            self.assertEqual(target.read_bytes(),corrupted);store.close()

    def test_same_logical_name_cannot_silently_reuse_as_new_evidence(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);store=storage.CompactStore(root/'phase',reserve_bytes=0,object_root=root/'objects',budget_root=root)
            first=store.npz('same.npz',**array_fixture())
            with self.assertRaises(FileExistsError):store.npz('same.npz',**array_fixture())
            self.assertTrue(Path(first['path']).is_file());store.close()

    def test_budget_rejection_precedes_object_creation(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);store=storage.CompactStore(root/'phase',maximum_bytes=1,reserve_bytes=0,object_root=root/'objects',budget_root=root)
            with self.assertRaises(storage.EvidenceStorageError):store.npz('too-large.npz',**array_fixture())
            self.assertFalse((root/'objects').exists());self.assertEqual(store.check()['evidence_bytes'],0);store.close()


class GzipStreamCPU(unittest.TestCase):
    def store(self,path,**kw):return storage.CompactStore(path,reserve_bytes=0,gzip_jsonl=True,gzip_stream=True,**kw)

    def test_one_standard_zero_mtime_stream_preserves_complete_original_lines(self):
        with TemporaryDirectory() as folder:
            s=self.store(folder);values=[dict(i=i,text='汉字\n',full=list(range(20))) for i in range(30)]
            for row in values:s.append('records.jsonl',row)
            target=Path(folder)/'records.jsonl.gz'
            with self.assertRaises(EOFError):gzip.decompress(target.read_bytes())
            self.assertEqual(s.check()['reserved_footer_bytes'],10)
            s.close();blob=target.read_bytes();self.assertEqual(blob[4:8],b'\0'*4)
            expected=b''.join((json.dumps(v,separators=(',',':'))+'\n').encode() for v in values)
            self.assertEqual(gzip.decompress(blob),expected)
            decoder=zlib.decompressobj(wbits=31);self.assertEqual(decoder.decompress(blob),expected)
            self.assertTrue(decoder.eof);self.assertEqual(decoder.unused_data,b'')

    def test_budget_failure_keeps_accepted_state_and_lines_closeable(self):
        with TemporaryDirectory() as folder:
            s=self.store(folder);first={'accepted':'yes'};s.append('records.jsonl',first)
            target=Path(folder)/'records.jsonl.gz';before=target.read_bytes();key=str(target.resolve());state=s._streams[key]
            original_compressor=state['compressor'];original_crc=state['crc'];original_size=state['size']
            stats=s.check();s.maximum_bytes=stats['evidence_bytes']+stats['reserved_footer_bytes']+1
            with self.assertRaises(storage.EvidenceStorageError):s.append('records.jsonl',dict(rejected=list(range(1000))))
            self.assertEqual(target.read_bytes(),before);self.assertIs(state['compressor'],original_compressor)
            self.assertEqual((state['crc'],state['size']),(original_crc,original_size))
            s.close();self.assertEqual(gzip.decompress(target.read_bytes()),(json.dumps(first,separators=(',',':'))+'\n').encode())

    def test_first_rejected_append_creates_no_file_or_state(self):
        with TemporaryDirectory() as folder:
            s=self.store(folder,maximum_bytes=0)
            with self.assertRaises(storage.EvidenceStorageError):s.append('records.jsonl',dict(row=1))
            self.assertEqual(list(Path(folder).iterdir()),[]);self.assertEqual(s._streams,{});s.close()

    def test_pending_footer_budget_shared_across_stores_and_ledgers(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);a=self.store(root/'a',budget_root=root);b=self.store(root/'b',budget_root=root)
            a.append('first.jsonl',dict(v=1));a.append('second.jsonl',dict(v=2))
            status=b.check();self.assertEqual(status['reserved_footer_bytes'],20)
            b.maximum_bytes=status['evidence_bytes']+20+1
            with self.assertRaises(storage.EvidenceStorageError):b.write('extra',b'12')
            a.close();b.close()
            self.assertEqual(gzip.decompress((root/'a/second.jsonl.gz').read_bytes()),b'{"v":2}\n')

    def test_context_exception_still_closes_accepted_ledger(self):
        with TemporaryDirectory() as folder:
            s=self.store(folder)
            with self.assertRaisesRegex(RuntimeError,'capture stopped'):
                with s:
                    s.append('records.jsonl',dict(accepted=1));raise RuntimeError('capture stopped')
            self.assertEqual(gzip.decompress((Path(folder)/'records.jsonl.gz').read_bytes()),b'{"accepted":1}\n')

    def test_close_idempotent_and_closed_writes_refused(self):
        with TemporaryDirectory() as folder:
            s=self.store(folder);s.append('records.jsonl',dict(v=1));s.close()
            path=Path(folder)/'records.jsonl.gz';before=path.read_bytes();s.close();self.assertEqual(before,path.read_bytes())
            for call in (lambda:s.append('records.jsonl',dict(v=2)),lambda:s.write('new',b'x'),lambda:s.npz('new.npz',a=np.zeros(1))):
                with self.assertRaises(storage.EvidenceStorageError):call()
            self.assertEqual(before,path.read_bytes())

    def test_crc_corruption_and_truncation_refused_by_standard_reader(self):
        with TemporaryDirectory() as folder:
            s=self.store(folder);s.append('records.jsonl',dict(v=list(range(100))));s.close()
            data=(Path(folder)/'records.jsonl.gz').read_bytes()
            with self.assertRaises(EOFError):gzip.decompress(data[:-4])
            bad=data[:-8]+bytes([data[-8]^1])+data[-7:]
            with self.assertRaises(gzip.BadGzipFile):gzip.decompress(bad)

    def test_existing_or_ambiguous_ledger_is_not_resumed_overwritten_or_deleted(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);existing=gzip.compress(b'{"old":1}\n',mtime=0);(root/'records.jsonl.gz').write_bytes(existing)
            s=self.store(root)
            with self.assertRaises(storage.EvidenceStorageError):s.append('records.jsonl',dict(new=1))
            self.assertEqual((root/'records.jsonl.gz').read_bytes(),existing);s.close()
            (root/'plain.jsonl').write_bytes(b'kept');t=self.store(root)
            with self.assertRaises(storage.EvidenceStorageError):t.append('plain.jsonl',dict(new=1))
            self.assertEqual((root/'plain.jsonl').read_bytes(),b'kept');t.close()

    def test_close_attempts_other_ledgers_after_one_failure_and_never_fakes_success(self):
        with TemporaryDirectory() as folder:
            s=self.store(folder);s.append('bad.jsonl',dict(v=1));s.append('good.jsonl',dict(v=2))
            target=Path(folder)/'bad.jsonl.gz'
            with target.open('ab') as output:output.write(b'external change')
            with self.assertRaises(storage.EvidenceStorageError):s.close()
            self.assertEqual(gzip.decompress((Path(folder)/'good.jsonl.gz').read_bytes()),b'{"v":2}\n')
            self.assertTrue(all(state['file'].closed for state in s._streams.values()))
            with self.assertRaises(storage.EvidenceStorageError):s.close()
            self.assertTrue(target.read_bytes().endswith(b'external change'))

    def test_stream_requires_explicit_gzip_and_no_destructor_finalization(self):
        with TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):storage.CompactStore(folder,gzip_stream=True)
            with self.assertRaises(TypeError):storage.CompactStore(folder,gzip_jsonl=True,gzip_stream=1)
            self.assertNotIn('__del__',storage.CompactStore.__dict__)


class CaptureMainFinalization(unittest.TestCase):
    """Execute only the real main AST with CPU mocks, never import its backend."""
    def run_main(self,folder,*,work_error=None,configuration_error=None,close_error=None,shared_root=False):
        path=EXAMPLES/'capture_dielectric_b3a.py';tree=ast.parse(path.read_text(encoding='utf-8-sig'))
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        args=SimpleNamespace(mode='cpu-reference',protocol=Path(folder)/'protocol.json',output=Path(folder)/'output',
            cases=None,reference_accelerator=None,reference_accelerator_audit=None,cpu_motion_reference_root=None,
            tile_size=None,footprint_samples_per_submit=0,
            evidence_root=Path(folder) if shared_root else None,npz_compression='lzma',npz_layout='F',gzip_stream=True)
        parser=Mock();parser.parse_args.return_value=args;store=Mock();store.check.return_value={}
        if configuration_error:store.json.side_effect=configuration_error
        if close_error:store.close.side_effect=close_error
        ctor=Mock(return_value=store);work=Mock(side_effect=work_error)
        ns=dict(__file__=str(path),argparse=SimpleNamespace(ArgumentParser=Mock(return_value=parser),BooleanOptionalAction=object()),
            __doc__='CPU mocked main',Path=Path,read_json=Mock(return_value=dict(cases=['case'],camera_samples=16,retention=dict(maximum_bytes=1234,free_reserve_bytes=0))),
            validate_protocol=Mock(),digest=Mock(return_value='fixed-sha'),pixel_reference=object(),CompactStore=ctor,cpu_references=work,
            time=__import__('time'))
        exec(compile(ast.Module(body=[main],type_ignores=[]),str(path),'exec'),ns)
        try:ns['main']()
        finally:
            store.close.assert_called_once()
            expected=(args.evidence_root or args.output).resolve()
            self.assertEqual(ctor.call_args.kwargs['budget_root'],expected)
            self.assertEqual(ctor.call_args.kwargs['object_root'],expected/'arrays')
            self.assertEqual(ctor.call_args.kwargs['npz_compression'],'lzma')
            self.assertEqual(ctor.call_args.kwargs['npz_layout'],'F')
            self.assertIs(ctor.call_args.kwargs['gzip_stream'],True)
            flags={call.args[0]:call.kwargs for call in parser.add_argument.call_args_list}
            self.assertEqual(flags['--npz-compression']['default'],'lzma')
            self.assertEqual(flags['--npz-layout']['default'],'F')
            self.assertIs(flags['--gzip-stream']['default'],True)
            self.assertIsNone(flags['--evidence-root'].get('default'))

    def test_main_defaults_use_private_output_root_and_close_success(self):
        with TemporaryDirectory() as folder:self.run_main(folder)

    def test_main_honors_explicit_shared_evidence_root(self):
        with TemporaryDirectory() as folder:self.run_main(folder,shared_root=True)

    def test_main_closes_when_work_raises(self):
        with TemporaryDirectory() as folder,self.assertRaisesRegex(RuntimeError,'physical mock failure'):
            self.run_main(folder,work_error=RuntimeError('physical mock failure'))

    def test_main_closes_when_configuration_write_raises(self):
        with TemporaryDirectory() as folder,self.assertRaisesRegex(RuntimeError,'budget mock failure'):
            self.run_main(folder,configuration_error=RuntimeError('budget mock failure'))

    def test_main_close_failure_propagates_and_preserves_work_failure_context(self):
        with TemporaryDirectory() as folder:
            with self.assertRaisesRegex(OSError,'footer mock failure') as caught:
                self.run_main(folder,work_error=RuntimeError('physical mock failure'),close_error=OSError('footer mock failure'))
            self.assertIsInstance(caught.exception.__context__,RuntimeError)
            self.assertIn('physical mock failure',str(caught.exception.__context__))


if __name__=='__main__':unittest.main()
