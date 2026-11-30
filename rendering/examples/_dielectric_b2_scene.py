"""Predeclared B2 geometry and ROIs; never selected from filtered output."""
import math

from phymeo_rendering.assets import DielectricMaterial, Material
from phymeo_rendering.cameras import Camera
from phymeo_rendering.scene import Instance, Pose, VisualScene
from _dielectric_scene import box, exposure, write_mesh


def detail_scene(root):
    """n=1.5 closed plate before 0.03m checks, >=2px after planar refraction."""
    plate = box(root,'detail-glass',(-.9,-.65,-1.5),(.9,.65,-1.))
    positions = [[],[]];normals = [[],[]];faces = [[],[]]
    for iy in range(100):
        for ix in range(134):
            left = -2.+ix*.03;right = min(2.,left+.03)
            bottom = -1.5+iy*.03;top = min(1.5,bottom+.03)
            parity = (ix+iy)%2;first = len(positions[parity])
            positions[parity].extend(((left,bottom,-3.),(right,bottom,-3.),(right,top,-3.),(left,top,-3.)))
            normals[parity].extend(((0.,0.,1.),)*4)
            faces[parity].extend(((first,first+1,first+2),(first,first+2,first+3)))
    boards = tuple(write_mesh(root,f'detail-checker-{i}',positions[i],normals[i],faces[i]) for i in range(2))
    return VisualScene('b2-declared-detail-plate',(plate,*boards),
        (DielectricMaterial('detail-glass',(1.,)*3,0.,0.,ior=1.5),
         Material('detail-dark',(.02,)*3,0.,1.),Material('detail-light',(.8,)*3,0.,1.)),
        (Instance(7,'detail-glass','detail-glass','plate'),
         Instance(21,'detail-checker-0','detail-dark','board'),
         Instance(22,'detail-checker-1','detail-light','board')))


def detail_exposure(scene):
    frame,_ = exposure(scene,width=256,height=192)
    return frame,Camera('b2-detail-view',frame.key,Pose(),256,192,200.,200.,128.,96.,.01,20.)


def rectangle_roi(width,height,bounds):
    import numpy as np
    x0,y0,x1,y1 = bounds
    if not 0 <= x0 < x1 <= width or not 0 <= y0 < y1 <= height:
        raise ValueError('frozen ROI rectangle outside image')
    mask = np.zeros((height,width),dtype=bool);mask[y0:y1,x0:x1] = True
    return mask


def film_object_roi(camera,*,silhouette_margin_px=2.):
    """Independent exact sphere intersections, eroded in screen pixels.

    Uses only the frozen frame0 camera and authored sphere coordinates; no RGB,
    path identity, denoising result or post-observation mask construction.
    """
    import numpy as np
    if silhouette_margin_px < 0:
        raise ValueError('silhouette margin must be nonnegative')
    y,x = np.indices((camera.height,camera.width),dtype=float)
    qx,qy,qz,qw = camera.world_pose.orientation_xyzw
    vector = np.array((qx,qy,qz));origin = np.asarray(camera.world_pose.position_m)
    def hits(dx,dy):
        direction = np.stack(((x+.5+dx-camera.cx_px)/camera.fx_px,
                              -(y+.5+dy-camera.cy_px)/camera.fy_px,-np.ones_like(x)),axis=-1)
        direction /= np.linalg.norm(direction,axis=-1)[...,None]
        cross = np.cross(vector,direction)
        direction += 2*(qw*cross+np.cross(vector,cross))
        inside = np.zeros(x.shape,dtype=bool)
        for center in ((-.72,0.,-3.),(.72,0.,-3.)):
            offset = origin-np.asarray(center)
            b = direction@offset;c = float(offset@offset)-.58**2
            inside |= (b < 0)&(b*b >= c)
        return inside
    result = hits(0.,0.)
    extent = math.ceil(silhouette_margin_px)
    for dy in range(-extent,extent+1):
        for dx in range(-extent,extent+1):
            if dx*dx+dy*dy <= silhouette_margin_px**2:
                result &= hits(dx,dy)
    return result


def detail_board_x(pixel_x):
    """Independent Snell calculation for a pixel-centre ray in the detail ROI."""
    slope = (pixel_x-128.)/200.
    inside_slope = slope/math.sqrt(1.5**2+(1.5**2-1.)*slope*slope)
    return 2.5*slope+.5*inside_slope
