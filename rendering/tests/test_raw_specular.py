"""Raw HDR reflection accumulation preserves other light and shares reprojection weights."""
from types import SimpleNamespace
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
from phymeo_rendering.specular_temporal import (
    RawDirectFrame, RawSpecularFrame, SpecularNeighbor, accumulate_raw_direct, denoise_raw_specular)


def frame(radiance=6., *, z=1., shot=0):
    rgb=np.full((8,14,3),radiance,np.float32)
    normal=np.zeros_like(rgb)
    normal[...,2]=1.
    depth=np.full(rgb.shape[:2],z,np.float32)
    direct=RawDirectFrame(rgb,rgb,depth,normal,np.full_like(depth,.3),shot=shot)
    return RawSpecularFrame(direct,np.full_like(rgb,.7),np.full_like(rgb,-.2),
                            np.full_like(rgb,1.2),normal)


class RecordingSpatial:
    def __init__(self):
        self.calls=[]
    def denoise(self, color, **guides):
        self.calls.append((color.copy(),guides))
        return SimpleNamespace(rgb=color.copy())


def test_no_history_composes_indirect_and_signed_residual_once():
    f=frame()
    oidn=RecordingSpatial()
    out=denoise_raw_specular(f,[],denoiser=oidn)
    np.testing.assert_allclose(out.beauty,6.5)
    np.testing.assert_allclose(out.specular,6.7)
    assert not out.history_weight.any()
    assert len(oidn.calls)==1 and oidn.calls[0][1]['prefilter_aux']
    np.testing.assert_allclose(oidn.calls[0][0],6.7)
    np.testing.assert_allclose(oidn.calls[0][1]['albedo'],1.)
    np.testing.assert_allclose(f.albedo,1.2)


def test_raw_radiance_is_accumulated_before_spatial_only_on_visible_matching_surfaces():
    cur, good=frame(),frame(6.3)
    shift=np.zeros((8,14,2),np.float32)
    shift[...,0]=1
    neighbors=[SpecularNeighbor(n.direct,shift) for n in (good,frame(50.,z=2.),frame(20.,shot=2))]
    oidn=RecordingSpatial()
    out=denoise_raw_specular(cur,neighbors,denoiser=oidn,estimate_reflection_motion=False)
    assert 0.4 < out.history_weight[3,3] <= .5
    assert out.history_weight[3,-1]==0
    assert np.all(oidn.calls[0][0][3,3] > 6.75) and np.all(oidn.calls[0][0][3,3] < 6.85)
    np.testing.assert_allclose(out.beauty[3,-1],6.5)
    values={cur.direct:np.ones_like(cur.indirect),good.direct:np.full_like(good.indirect,3.)}
    result,weight=accumulate_raw_direct(cur.direct,neighbors[:1],values=values,estimate_reflection_motion=False)
    np.testing.assert_array_equal(weight,out.history_weight)
    assert 1.5 < result[3,3,0] < 2.0 and result[3,-1,0] == 1.


def test_flat_black_misses_and_incompatible_raw_exposures_reject_history():
    current=frame(0.,z=np.inf)
    current.indirect[:]=0.
    other=frame(8.)
    zero=np.zeros((8,14,2),np.float32)
    out=denoise_raw_specular(current,[SpecularNeighbor(other.direct,zero)],denoiser=RecordingSpatial())
    assert not out.specular.any() and not out.history_weight.any()
    current=frame(.001)
    _,w=accumulate_raw_direct(current.direct,[SpecularNeighbor(other.direct,zero)],estimate_reflection_motion=False)
    assert not w.any()
    with pytest.raises(ValueError,match="strength"):
        denoise_raw_specular(current,[],strength=1.1,denoiser=RecordingSpatial())


def test_raw_transfer_preserves_rgb_ratios_zero_samples_and_object_boundaries():
    current,other=frame(),frame(6.3)
    for f in (current,other):
        f.direct.specular[...] *= np.float32([.5,1.,2.])
        f.direct.depth[:,8:] = 3.
    current.direct.specular[3,3]=0.
    zero=np.zeros((8,14,2),np.float32)
    estimate,weight=accumulate_raw_direct(current.direct,[SpecularNeighbor(other.direct,zero)])
    assert np.all(estimate[3,3]==0) and weight[3,3]>0
    np.testing.assert_allclose(estimate[...,2],2*estimate[...,1])
    np.testing.assert_allclose(estimate[...,1],2*estimate[...,0])
    assert np.all(weight[:,7:9]==0)
    assert np.max(estimate)>1
    unchanged,_=accumulate_raw_direct(current.direct,[SpecularNeighbor(other.direct,zero)],strength=0)
    np.testing.assert_array_equal(unchanged,current.direct.specular)


def test_raw_exr_sequence_uses_current_residual_and_stops_at_cut_and_gap(tmp_path):
    import json
    exr=pytest.importorskip("OpenEXR")
    from phymeo_rendering.adapters.cycles_sequence import filter_shot
    from phymeo_rendering.adapters.cycles_raw import read_raw_specular_exr

    src=tmp_path/"captures"
    src.mkdir()
    ones=np.ones((12,17),np.float32)
    matrix=np.eye(4).tolist()
    for i, shot, light in ((4,"A",3.),(5,"B",7.),(6,"A",3.8),(9,"A",5.)):
        channels={"Object.V":ones,"Depth.V":ones,"Roughness.V":ones*.3}
        for key,val in (("RawDirect",light),("RawIndirect",.5),("Residual",.25),("DenoisingAlbedo",1.4)):
            channels.update({f"{key}.{axis}":ones*val for axis in "RGB"})
        for key in ("Position","Normal","DenoisingNormal"):
            channels.update({f"{key}.{axis}":ones*(axis=="Z") for axis in "XYZ"})
        exr.File({},channels).write(str(src/f"capture-{i:04}.exr"))
        pose=dict(size=[17,12],world_to_clip=matrix,world_to_camera=np.diag([1,1,-1,1]).tolist(),
                  world={"1":matrix},shot=shot)
        (src/f"pose-{i:04}.json").write_text(json.dumps(pose))
    assert filter_shot(src,tmp_path/"out",mode="raw-first",denoiser=RecordingSpatial())==4
    for i,expected in ((4,3.75),(5,7.75),(6,4.55),(9,5.75)):
        with exr.File(str(tmp_path/"out"/f"filtered-{i:04}.exr")) as image:
            np.testing.assert_allclose(image.channels()["RGB"].pixels,expected)
    missing=tmp_path/"legacy.exr"
    exr.File({},{"Object.V":ones,"Depth.V":ones}).write(str(missing))
    with pytest.raises(ValueError,match="RawDirect.*raw_direct=True"):
        read_raw_specular_exr(missing)
