"""Regression oracles for rigid reprojection and the lossless Cycles AOV adapter."""
import numpy as np
import pytest

from phymeo_rendering.adapters.cycles_passes import rigid_screen_motion, read_specular_exr


def test_current_to_neighbor_motion_and_invalid_guides():
    # w_clip = world +Z; +X moves right, +Y moves up in the image.
    clip = [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,1,0]]
    identity = np.eye(4)
    pose = {'size':[4,2], 'world_to_clip':clip, 'world':{'1':identity.tolist()}}
    moved = identity.copy()
    moved[:3,3] = [.5,.5,.25]
    other = dict(pose, world={'1':moved.tolist()})
    pos = np.zeros((2,4,3),np.float32)
    pos[:,:,2] = .75
    ids = np.ones((2,4),int)
    ids[0,0] = 0
    flow,depth = rigid_screen_motion(pos,ids,pose,other,return_depth=True)
    assert np.isnan(flow[0,0]).all() and np.isnan(depth[0,0])
    np.testing.assert_allclose(flow[1,:,0],1)
    np.testing.assert_allclose(flow[1,:,1],-.5)
    np.testing.assert_allclose(depth[1],1)
    # Integer pixel centers, aperture sampling and original hit jitter cannot
    # introduce motion when both transforms are the same.
    np.testing.assert_allclose(rigid_screen_motion(pos,ids,pose,pose)[ids>0],0)


def test_camera_translation_and_points_behind_neighbor():
    matrix = np.eye(4)
    matrix[3] = [0,0,1,0]
    cam = np.eye(4)
    cam[0,3] = -.5
    cur = dict(size=[2,1],world_to_clip=matrix.tolist(),world={'5':np.eye(4).tolist()})
    other = dict(cur,world_to_clip=(matrix @ cam).tolist())
    p = np.array([[[.2,0,1.], [0,0,-1.]]])
    result = rigid_screen_motion(p,np.array([[5,5]]),cur,other)
    np.testing.assert_allclose(result[0,0],[-.5,0],atol=1e-6)
    assert np.isnan(result[0,1]).all()


def test_read_layered_exr_to_linear_frame(tmp_path):
    E = pytest.importorskip('OpenEXR')
    pytest.importorskip('cv2')
    vals = {}
    for layer,axes,v in [('Beauty','RGB',12),('Specular','RGB',10),('Position','XYZ',2),
                         ('Normal','XYZ',1),('Depth','V',2),('Roughness','V',.2)]:
        for ax in axes:
            vals[layer+'.'+ax] = np.full((2,3),v,np.float32)
    vals['Object.V'] = np.array([[0,1,1],[1,1,1]],np.float32)
    path = tmp_path/'test.exr'
    E.File({},vals).write(str(path))
    frame, position = read_specular_exr(path,shot='table')
    assert frame.shot=='table' and np.isinf(frame.depth[0,0])
    np.testing.assert_array_equal(position,np.full((2,3,3),2))
    np.testing.assert_array_equal(frame.beauty-frame.specular,2)


def test_ortho_depth_is_not_homogeneous_w():
    mat = np.eye(4)
    pose = dict(size=[2,1], world_to_clip=mat.tolist(), world_to_camera=mat.tolist(),
                world={'2':mat.tolist()})
    pos = np.array([[[0,0,-2],[0,0,-3]]],np.float32)
    ids = np.array([[2,2]])
    flow, z = rigid_screen_motion(pos,ids,pose,pose,return_depth=True)
    np.testing.assert_array_equal(z, [[2,3]])
    np.testing.assert_array_equal(flow,0)
    del pose['world_to_camera']
    with pytest.raises(ValueError,match='orthographic reprojection'):
        rigid_screen_motion(pos,ids,pose,pose,return_depth=True)


def test_cropped_motion_uses_full_sensor_scale_and_local_origins():
    clip = np.eye(4)
    clip[3] = [0,0,1,0]
    cur = dict(size=[10,8], world_to_clip=clip.tolist(), world={'1':np.eye(4).tolist()})
    shifted = np.eye(4)
    shifted[:2,3] = [.4,.5]
    other = dict(cur, world={'1':shifted.tolist()})
    positions = np.zeros((8,10,3),np.float32)
    positions[:,:,2] = 1
    ids = np.ones((8,10),int)
    full = rigid_screen_motion(positions, ids, cur, other)
    src = dict(cur, top_down_crop_xyxy=[2,1,7,5])
    dst = dict(other, top_down_crop_xyxy=[3,3,8,7])
    crop = positions[1:5,2:7]
    got = rigid_screen_motion(crop, ids[1:5,2:7], src, dst)
    np.testing.assert_allclose(got, full[1:5,2:7] - [1,2])
    with pytest.raises(ValueError, match='crop'):
        rigid_screen_motion(crop, ids[1:5,2:7], src, dict(dst, top_down_crop_xyxy=[3,3,9,7]))
