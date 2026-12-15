"""Native pinhole reprojection with analytical rigid and camera transforms."""

from dataclasses import replace
from unittest import TestCase

import numpy as np

from phymeo_rendering.assets import Mesh, Material
from phymeo_rendering.cameras import Camera
from phymeo_rendering.rigid_motion import rigid_screen_motion
from phymeo_rendering.scene import FrameKey, Instance, NodePose, Pose, SceneFrame, VisualScene


class NativeMotionTests(TestCase):
    def setUp(self):
        self.scene = VisualScene('s', (Mesh('box', 'unopened.gltf'),),
            (Material('mat', (.2,)*3, .1, .4),),
            (Instance(1,'box','mat','a',Pose((.8,1.,-.5))),
             Instance(2**32-1,'box','mat','b')))
        key = FrameKey('s','lab',0,3,3,'authored')
        self.frame = SceneFrame(key, .2, (NodePose('a',Pose()),NodePose('b',Pose())))
        self.cam = Camera('view',key,Pose(),5,3,4.,6.,2.5,1.5,.1,100.)
        self.ids = np.ones((3,5),np.uint32)
        self.depth = np.full((3,5), 2., np.float32)

    def project(self, previous=None, camera=None):
        return rigid_screen_motion(self.scene, self.frame, self.cam, previous or self.frame,
                                   camera or self.cam, self.ids, self.depth)

    def test_static_and_jitter(self):
        move,z = self.project()
        self.assertEqual(move.dtype, np.float32)
        self.assertEqual(z.dtype, np.float32)
        np.testing.assert_array_equal(move, 0.)
        np.testing.assert_array_equal(z,self.depth)
        self.cam = replace(self.cam, cx_px=2.5+3/16, cy_px=1.5-1/16)
        move,z = self.project(camera=replace(self.cam, cx_px=2.5-5/16, cy_px=1.5+5/16))
        np.testing.assert_allclose(move[:,:,0], -.5, atol=5e-7)
        np.testing.assert_allclose(move[:,:,1], .375, atol=5e-7)
        np.testing.assert_array_equal(z,self.depth)

    def test_rigid_shift_and_camera_translation(self):
        self.ids[0] = 2**32-1
        previous_key = replace(self.frame.key, tick=2, revision=2)
        previous = SceneFrame(previous_key, .1, (NodePose('b',Pose()),NodePose('a',Pose((1.,1.,0.)))))
        camera = replace(self.cam, frame_key=previous_key, world_pose=Pose((.5,0.,0.)))
        move,z = self.project(previous,camera)
        np.testing.assert_allclose(move[0,:,0], -1., atol=5e-7)
        np.testing.assert_allclose(move[0,:,1], 0., atol=5e-7)
        np.testing.assert_allclose(move[1:,:,0], 1., atol=5e-7)
        np.testing.assert_allclose(move[1:,:,1], -3., atol=5e-7)
        np.testing.assert_array_equal(z,self.depth)

    def test_depth_and_focal_length(self):
        camera = replace(self.cam, world_pose=Pose((0.,0.,2.)), fx_px=12.)
        move,z = self.project(camera=camera)
        np.testing.assert_array_equal(z,4.)
        # 1.5x horizontally and 0.5x vertically about the optical centre.
        y,x = np.indices(self.ids.shape)
        np.testing.assert_allclose(move[:,:,0], .5*(x-2), atol=5e-7)
        np.testing.assert_allclose(move[:,:,1], -.5*(y-1), atol=5e-7)

    def test_node_rotation_around_offset_pivot_and_inverse_camera(self):
        q = (0.,0.,.5**.5,.5**.5)
        previous = replace(self.frame, nodes=(NodePose('a', Pose((.5,0.,0.),q)), self.frame.nodes[1]))
        # Current optical center at X=0, Y=0; 90° around world Z plus +0.5X.
        move,z = self.project(previous)
        np.testing.assert_allclose(move[1,3], [0.,-1.5], atol=5e-7)
        np.testing.assert_allclose(move[1,2], [1.,0.], atol=5e-7)
        camera = replace(self.cam, world_pose=Pose((.5,0.,0.),q))
        move,z = self.project(previous,camera)
        np.testing.assert_allclose(move, 0., atol=5e-7)
        np.testing.assert_array_equal(z,self.depth)

    def test_misses_and_clipping(self):
        self.ids[0,:2] = [0,9]
        self.depth[1] = [0., np.inf, np.nan, -1., 101.]
        move,z = self.project()
        self.assertTrue(np.isnan(move[0,:2]).all() and np.isnan(z[0,:2]).all())
        self.assertTrue(np.isnan(move[1]).all() and np.isnan(z[1]).all())
        self.assertTrue(np.isfinite(move[2]).all() and np.isfinite(z[2]).all())
        away = replace(self.cam, world_pose=Pose(orientation_xyzw=(0.,1.,0.,0.)))
        for camera in (away,replace(self.cam, near_m=3.),replace(self.cam, far_m=1.5)):
            move,z = self.project(camera=camera)
            self.assertTrue(np.isnan(move).all() and np.isnan(z).all())

    def test_world_and_sensor_mismatch(self):
        for key in (replace(self.frame.key, epoch=1),replace(self.frame.key, world_id='other')):
            with self.assertRaisesRegex(ValueError, 'world and epoch'):
                self.project(replace(self.frame,key=key), replace(self.cam,frame_key=key))
        with self.assertRaisesRegex(ValueError, 'dimensions'):
            self.project(camera=replace(self.cam, height=2))
        with self.assertRaisesRegex(ValueError, 'frame_key'):
            self.project(camera=replace(self.cam,frame_key=replace(self.frame.key,tick=0)))
        for invalid in (self.ids.astype(float), self.ids[:,0], -self.ids.astype(int),
                        np.full(self.ids.shape, 2**32, np.uint64)):
            with self.assertRaisesRegex(ValueError, 'instance_id'):
                rigid_screen_motion(self.scene, self.frame, self.cam, self.frame,
                                    self.cam, invalid, self.depth)
        with self.assertRaisesRegex(ValueError, 'forward_depth'):
            self.depth = self.depth.T
            self.project()

    def test_large_off_center_crop_with_unit_translation_across_work_blocks(self):
        # The second block begins at row 512. Surface depth is interleaved
        # to catch accidental use of block-local Y or Euclidean distance.
        self.cam = replace(self.cam, width=512, height=515, fx_px=760., fy_px=720.,
                           cx_px=913., cy_px=-61.)
        self.depth = np.broadcast_to(np.float32([1., 4.] * 256), (515,512))
        self.ids = np.ones_like(self.depth, np.uint32)
        previous = replace(self.frame, nodes=(NodePose('a', Pose((0., 1., 0.))), self.frame.nodes[1]))
        flow, z = self.project(previous)
        np.testing.assert_array_equal(z, self.depth)
        np.testing.assert_allclose(flow[...,0], 0., atol=1e-4)
        np.testing.assert_allclose(flow[...,1], -720./self.depth, atol=2e-4)
