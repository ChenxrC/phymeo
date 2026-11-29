"""Independent public storage API tests; no artifact paths or GPU dependencies."""
import gzip
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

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


if __name__=='__main__':unittest.main()
