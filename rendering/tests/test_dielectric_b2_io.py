"""Stop on limited storage or stale guides, before filtering or partial output."""
from dataclasses import asdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ImportError:
    np = None

sys.path.insert(0,str(Path(__file__).parents[1]/'examples'))
from _dielectric_b2_io import CompactStore,EvidenceStorageError,paired_readback
from phymeo_rendering.backends._native_dielectric_guides import guide_frame
from phymeo_rendering.cameras import Camera
from phymeo_rendering.scene import FrameKey,Pose,SceneFrame


class CompactEvidenceTests(unittest.TestCase):
    def test_budget_rejection_never_overwrites_or_partially_writes(self):
        with TemporaryDirectory() as root:
            store = CompactStore(root,maximum_bytes=12,reserve_bytes=0)
            store.write('evidence.bin',b'kept')
            with self.assertRaises(EvidenceStorageError):store.write('too-large.bin',b'x'*20)
            self.assertFalse((Path(root)/'too-large.bin').exists())
            self.assertEqual((Path(root)/'evidence.bin').read_bytes(),b'kept')
            with self.assertRaises(FileExistsError):store.write('evidence.bin',b'next')
            self.assertEqual((Path(root)/'evidence.bin').read_bytes(),b'kept')

    def test_free_space_reserve_is_enforced_before_any_evidence(self):
        with TemporaryDirectory() as root:
            with self.assertRaisesRegex(EvidenceStorageError,'below reserve'):
                CompactStore(root,reserve_bytes=2**63)
            self.assertEqual(list(Path(root).iterdir()),[])


@unittest.skipUnless(np is not None,'paired buffer checks require optional NumPy')
class PairedGuideTests(unittest.TestCase):
    def fixture(self):
        key = FrameKey('b2-io','authored',0,0,0,'authored')
        frame = SceneFrame(key,0.,())
        camera = Camera('view',key,Pose(),2,2,2.,2.,1.,1.,.01,20.)
        data = np.zeros((2,2,12),dtype='<f4');data[...,:3]=.2
        data[...,3]=.5;data[...,6]=-.5;data[...,7]=1.;data[...,8]=.5
        tags = dict(frame_key=asdict(key),time_s=0.,batch_index=7)
        guides = guide_frame(data.tobytes(),width=2,height=2,batches=8,
            camera_samples=16,fresnel_samples=8,accumulated=True)
        guides.update(tags)
        rgb = dict(width=2,height=2,format='RGBA32F_LE',space='scene-linear-before-exposure',
            data=np.ones((2,2,4),dtype='<f4').tobytes(),batches=8,
            nominal_fresnel_path_budget_per_pixel=1024,**tags)
        return rgb,guides,frame,camera

    def test_terminal_mean_packing_and_nonunit_normal_are_preserved(self):
        rgb,guides,frame,camera = self.fixture()
        rgba,packed = paired_readback(rgb,guides,frame,camera,history_batches=8,accumulated=True)
        self.assertEqual(rgba.shape,(2,2,4))
        np.testing.assert_array_equal(packed[...,6],np.full((2,2),-.5))
        self.assertTrue((np.linalg.norm(packed[...,4:7],axis=2)<1.).all())

    def test_stale_frame_time_batch_or_count_is_rejected(self):
        for field,value in (('frame_key',{}),('time_s',1.),('batch_index',6),('rgb_history_batches',7),('batches',7)):
            rgb,guides,frame,camera = self.fixture();guides[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                paired_readback(rgb,guides,frame,camera,history_batches=8,accumulated=True)

    def test_sensor_or_malformed_guide_is_not_a_denoising_feature(self):
        rgb,guides,frame,camera = self.fixture();guides['format']='R32_UINT'
        with self.assertRaisesRegex(ValueError,'packing'):
            paired_readback(rgb,guides,frame,camera,history_batches=8,accumulated=True)
        rgb,guides,frame,camera = self.fixture()
        data = np.frombuffer(guides['data'],'<f4').copy().reshape(2,2,12);data[...,8]=0.
        guides['data']=data.tobytes()
        with self.assertRaisesRegex(ValueError,'partition'):
            paired_readback(rgb,guides,frame,camera,history_batches=8,accumulated=True)


if __name__=='__main__':
    unittest.main()
