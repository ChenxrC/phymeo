"""Packing and validation of explicitly authored finite area emitters."""
from ctypes import sizeof
from dataclasses import replace

import pytest
from phymeo_rendering.studio import AreaEmitter,StudioLighting
from phymeo_rendering.backends._native_studio import NativeStudio,NativeStudioRig,pack_studio

def emitter(shape="disk"):
    return AreaEmitter((1.,2.,3.),(0.,.3,0.),(0.,0.,.2),(1.,.6,.1),shape)

def test_legacy_and_explicit_studio_layouts_are_distinct():
    legacy,evidence=pack_studio(StudioLighting())
    assert type(legacy) is NativeStudio and sizeof(legacy)==144
    assert len(evidence["panels"])==2 and legacy.panels[0].half_u[3]==0
    explicit,diag=pack_studio(StudioLighting(emitters=(emitter(),emitter("rectangle"),emitter())))
    assert type(explicit) is NativeStudioRig and sizeof(explicit)==528
    assert explicit.panels[0].half_u[3]==4
    assert [p.position[3] for p in explicit.panels[:3]]==[1.,0.,1.]
    assert explicit.panels[2].emission[:3]==pytest.approx((1.,.6,.1))
    assert len(diag["panels"])==3
    sky_only,diag=pack_studio(StudioLighting(emitters=()))
    assert sky_only.panels[0].half_u[3]==1 and diag["panels"]==[]

def test_invalid_explicit_studios_are_rejected():
    with pytest.raises(ValueError): replace(emitter(),shape="triangle")
    with pytest.raises(ValueError): replace(emitter(),half_v_m=emitter().half_u_m)
    with pytest.raises(ValueError): replace(emitter(),radiance=(-1.,0.,0.))
    with pytest.raises(ValueError): StudioLighting(emitters=(emitter(),)*9)


def test_sapien_rejects_explicit_emitters_before_allocating():
    from phymeo_rendering.backends import UnsupportedRequestError
    from phymeo_rendering.backends.sapien import SapienConfig
    from phymeo_rendering.pipeline import RenderPath
    with pytest.raises(UnsupportedRequestError,match="explicit area emitter"):
        SapienConfig(path=RenderPath.PATH_TRACE,studio=StudioLighting(emitters=(emitter(),)))
