"""CPU trajectory anchors: replay slicing must not rescale the original motion."""
from contextlib import redirect_stderr
from io import StringIO
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import numpy
    import PIL
except ImportError:
    film=None
else:
    sys.path.insert(0,str(Path(__file__).parents[1]/'examples'))
    import film_native_dielectric as film

from phymeo_rendering.assets import Material,Mesh
from phymeo_rendering.scene import Instance,VisualScene


@unittest.skipUnless(film,'film replay requires the optional NumPy/Pillow example dependencies')
class FilmReplayTests(unittest.TestCase):
    def scene(self):
        return VisualScene('replay-cpu',(Mesh('unread','not-loaded.gltf'),),
            (Material('matte',(.5,)*3,0.,1.),),
            tuple(Instance(i+1,'unread','matte',node) for i,node in enumerate(('water','glass','bubble'))))

    def test_frame112_matches_frozen_original_camera_anchor(self):
        frame,camera=film.demo_exposure(self.scene(),{},112,fps=30,total_frames=300,width=960,height=540)
        self.assertAlmostEqual(frame.time_s,112/30)
        expected=(.14289453592656065,-.06996633405133655,.05531178909531003)
        for actual,target in zip(camera.world_pose.position_m,expected):self.assertAlmostEqual(actual,target,places=13)
        expected_q=(.011432082414872119,.023363925691750165,-.0002671887342206832,.9996616242899943)
        self.assertAlmostEqual(abs(sum(a*b for a,b in zip(camera.world_pose.orientation_xyzw,expected_q))),1.,places=12)
        self.assertEqual(frame.key.tick,112)

    def test_quarter_period_has_hand_computable_positions(self):
        frame,camera=film.demo_exposure(self.scene(),{},75,fps=30,total_frames=300,width=960,height=540)
        self.assertAlmostEqual(frame.time_s,2.5)
        expected=(.2,0.,.06/math.sqrt(2.))
        for actual,target in zip(camera.world_pose.position_m,expected):self.assertAlmostEqual(actual,target,places=13)
        nodes={n.node_id:n.world_pose for n in frame.nodes}
        self.assertAlmostEqual(nodes['water'].position_m[1],.045)
        self.assertAlmostEqual(nodes['glass'].position_m[1],-.027)
        self.assertAlmostEqual(nodes['bubble'].position_m[1],.125)

    def test_shader_only_change_has_distinct_product_identity(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);library=root/'phymeo_native.dll'
            library.write_bytes(b'unchanged-library')
            shader=root/'transport.spv';shader.write_bytes(b'old-spirv')
            original=film.native_product_identity(library,root)
            (root/'unrelated.png').write_bytes(b'not-render-code')
            self.assertEqual(film.native_product_identity(library,root),original)
            shader.write_bytes(b'new-spirv')
            revised=film.native_product_identity(library,root)
            self.assertEqual(revised['library_sha256'],original['library_sha256'])
            self.assertNotEqual(revised['shader_sha256'],original['shader_sha256'])
            self.assertNotEqual(revised['bundle_sha256'],original['bundle_sha256'])
            self.assertEqual(set(revised['shader_sha256']),{'transport.spv'})

    def test_invalid_replay_range_rejects_before_assets_or_gpu(self):
        with TemporaryDirectory() as directory:
            target=Path(directory)/'not-created'
            for extra in (['--start-frame','-1'],['--start-frame','300'],['--limit-frames','0']):
                args=['film_native_dielectric.py','--library','unused.dll','--output',str(target),'--seconds','10',*extra]
                with self.subTest(extra=extra),patch.object(sys,'argv',args),redirect_stderr(StringIO()),self.assertRaises(SystemExit) as error:
                    film.main()
                self.assertEqual(error.exception.code,2)
                self.assertFalse(target.exists())


if __name__=='__main__':unittest.main()
