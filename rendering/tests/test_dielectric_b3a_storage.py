"""Lossless opt-in evidence ledgers preserve legacy data and enforce disk bytes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import json
import sys
import unittest
sys.path.insert(0,str(Path(__file__).parents[1]/'examples'))
from _dielectric_b2_io import CompactStore,EvidenceStorageError

class LosslessLedgerTests(unittest.TestCase):
    def test_legacy_default_has_exact_original_jsonl_bytes(self):
        with TemporaryDirectory() as directory:
            store=CompactStore(directory,reserve_bytes=0)
            store.append('rows.jsonl',dict(index=0,values=[None,True,-0.0,2**55],text='\u6c34'))
            self.assertEqual((Path(directory)/'rows.jsonl').read_bytes(),b'{"index":0,"values":[null,true,-0.0,36028797018963968],"text":"\\u6c34"}\n')
            self.assertFalse((Path(directory)/'rows.jsonl.gz').exists())

    def test_members_roundtrip_every_field_in_order_and_preserve_serialized_bytes(self):
        rows=[dict(tag='glass/'+str(i),budget=dict(camera=16,fresnel=8,events=32),
            counters=dict(actual=2**54+i,unknown=None,lod_bits=1092616192),
            guides=[-0.0,.25,1.],metadata={'unicode':'\u6c34','payload':['complete']*1000}) for i in range(3)]
        with TemporaryDirectory() as directory:
            root=Path(directory);plain=CompactStore(root/'plain',reserve_bytes=0);packed=CompactStore(root/'packed',reserve_bytes=0,gzip_jsonl=True)
            for row in rows:plain.append('batches.jsonl',row);packed.append('batches.jsonl',row)
            actual=(root/'packed/batches.jsonl.gz').read_bytes();expected=(root/'plain/batches.jsonl').read_bytes()
            self.assertEqual(gzip.decompress(actual),expected)
            with gzip.open(root/'packed/batches.jsonl.gz','rt',encoding='utf-8') as stream:self.assertEqual([json.loads(line) for line in stream],rows)
            self.assertFalse((root/'packed/batches.jsonl').exists())
            duplicate=CompactStore(root/'again',reserve_bytes=0,gzip_jsonl=True)
            for row in rows:duplicate.append('batches.jsonl',row)
            self.assertEqual((root/'again/batches.jsonl.gz').read_bytes(),actual)

    def test_capacity_counts_actual_compressed_bytes_and_preserves_failed_append(self):
        row={'payload':'complete metadata '*3000}
        serialized=(json.dumps(row,separators=(',',':'))+'\n').encode()
        compressed=gzip.compress(serialized,compresslevel=6,mtime=0)
        self.assertGreater(len(serialized),2*len(compressed))
        with TemporaryDirectory() as directory:
            store=CompactStore(directory,maximum_bytes=2*len(compressed)-1,reserve_bytes=0,gzip_jsonl=True)
            store.append('batches.jsonl',row);path=Path(directory)/'batches.jsonl.gz';before=path.read_bytes()
            self.assertEqual(store.check()['evidence_bytes'],len(compressed))
            with self.assertRaises(EvidenceStorageError):store.append('batches.jsonl',row)
            self.assertEqual(path.read_bytes(),before)
            self.assertEqual(gzip.decompress(before),serialized)

    def test_plain_and_compressed_modes_cannot_create_ambiguous_evidence(self):
        for first_gzip in (False,True):
            with self.subTest(first_gzip=first_gzip),TemporaryDirectory() as directory:
                first=CompactStore(directory,reserve_bytes=0,gzip_jsonl=first_gzip);first.append('rows.jsonl',{'index':0})
                before={p.name:p.read_bytes() for p in Path(directory).iterdir()}
                second=CompactStore(directory,reserve_bytes=0,gzip_jsonl=not first_gzip)
                with self.assertRaises(EvidenceStorageError):second.append('rows.jsonl',{'index':1})
                self.assertEqual({p.name:p.read_bytes() for p in Path(directory).iterdir()},before)

    def test_only_jsonl_appends_are_compressed_other_evidence_bytes_are_exact(self):
        with TemporaryDirectory() as directory:
            store=CompactStore(directory,reserve_bytes=0,gzip_jsonl=True);value={'accepted':True,'scope':'original'}
            store.json('metadata.json',value);store.write('float-payload.bin',b'\x00\xff\x80\x00');store.append('rows.jsonl',value)
            self.assertEqual((Path(directory)/'metadata.json').read_bytes(),json.dumps(value,indent=2).encode())
            self.assertEqual((Path(directory)/'float-payload.bin').read_bytes(),b'\x00\xff\x80\x00')
            self.assertEqual({p.name for p in Path(directory).iterdir()},{'metadata.json','float-payload.bin','rows.jsonl.gz'})

    def test_mode_is_explicit_bool_and_compressed_logical_name_is_jsonl(self):
        with TemporaryDirectory() as directory:
            for mode in (None,0,1,'gzip'):
                with self.subTest(mode=mode),self.assertRaises(TypeError):CompactStore(Path(directory)/'invalid',reserve_bytes=0,gzip_jsonl=mode)
            self.assertFalse((Path(directory)/'invalid').exists())
            store=CompactStore(Path(directory)/'valid',reserve_bytes=0,gzip_jsonl=True)
            with self.assertRaises(ValueError):store.append('metadata.json',{'index':1})
            self.assertEqual(list((Path(directory)/'valid').iterdir()),[])
