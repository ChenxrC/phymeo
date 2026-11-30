"""Fixed diagnostic inputs for B1, separate from display or renderer changes."""
import math

from _dielectric_scene import write_mesh, sphere, exposure
from phymeo_rendering.assets import DielectricMaterial, Material
from phymeo_rendering.dielectric_geometry import validate_dielectric_boundary
from phymeo_rendering.mesh_data import load_mesh
from phymeo_rendering.scene import Instance, Pose, VisualScene


def edge_parameters(width=96,height=64):
    fx=128.*width/96
    slope=.375
    intercept=32.125*width/96
    return dict(width=width,height=height,fx=fx,fy=fx,cx=width/2,cy=height/2,
                pixel_slope=slope,pixel_intercept=intercept,
                side_slope=-slope,side_intercept=(slope*height/2+intercept-width/2)*2/fx)


def opaque_edge(root,*,width=96,height=64,control=None):
    p=edge_parameters(width,height)
    # In world coordinates the front edge is x<=k*y+b, at z=-2 metres.
    k,b=p['side_slope'],p['side_intercept']
    if control=='full':k,b=0.,4.
    points=[(-4.,-2.,-2.),(k*-2+b,-2.,-2.),(k*2+b,2.,-2.),(-4.,2.,-2.)]
    if control=='empty':points=[(100.,-2.,-2.),(104.,-2.,-2.),(104.,2.,-2.),(100.,2.,-2.)]
    mesh=write_mesh(root,'edge',points,((0.,0.,1.),)*4,((0,1,2),(0,2,3)))
    # A black metallic absorber has no diffuse lobe. A separate full-field
    # endpoint capture measures the small angle-dependent environment BRDF.
    objects=(Instance(7,'edge','black','edge'),)
    return VisualScene('quality-opaque-edge-'+str(control),(mesh,),
                       (Material('black',(0.,)*3,1.,1.),),objects),p


def absorbing_prism(root,*,width=96,height=64):
    p=edge_parameters(width,height);k,b=p['side_slope'],p['side_intercept']
    polygon=[(-4.,-2.),(k*-2+b,-2.),(k*2+b,2.),(-4.,2.)]
    front=[(x,y,-2.) for x,y in polygon];back=[(x,y,-2.4) for x,y in polygon]
    sides=[(front,(0.,0.,1.)),(list(reversed(back)),(0.,0.,-1.))]
    for i in range(4):
        j=(i+1)%4;dx,dy=polygon[j][0]-polygon[i][0],polygon[j][1]-polygon[i][1]
        length=math.hypot(dx,dy)
        sides.append(([front[i],back[i],back[j],front[j]],(dy/length,-dx/length,0.)))
    positions,normals,faces=[],[],[]
    for points,normal in sides:
        a=len(positions);positions.extend(points);normals.extend((normal,)*4)
        faces.extend(((a,a+1,a+2),(a,a+2,a+3)))
    mesh=write_mesh(root,'prism',positions,normals,faces)
    validate_dielectric_boundary(load_mesh(mesh))
    material=DielectricMaterial('absorber',(1.,)*3,0.,0.,ior=1.,attenuation_color=(.0625,)*3,attenuation_distance=1.)
    return VisualScene('quality-matched-ior-prism',(mesh,),(material,),(Instance(7,'prism','absorber','prism'),)),p


def sphere_checker(root,*,segments=16,rings=8):
    orb=sphere(root,'orb',radius=.6,segments=segments,rings=rings)
    positions=[[],[]];normals=[[],[]];faces=[[],[]]
    for row in range(16):
        for col in range(24):
            color=(row+col)%2;x,y=-3.+col*.25,-2.+row*.25;a=len(positions[color])
            positions[color].extend(((x,y,-5.),(x+.25,y,-5.),(x+.25,y+.25,-5.),(x,y+.25,-5.)))
            normals[color].extend(((0.,0.,1.),)*4);faces[color].extend(((a,a+1,a+2),(a,a+2,a+3)))
    boards=tuple(write_mesh(root,f'board-{i}',positions[i],normals[i],faces[i]) for i in range(2))
    scene=VisualScene(f'quality-sphere-{segments}-{rings}',(orb,*boards),
        (DielectricMaterial('glass',(1.,)*3,0.,0.,ior=1.5),Material('dark',(.02,)*3,0.,1.),Material('light',(.85,)*3,0.,1.)),
        (Instance(7,'orb','glass','orb'),Instance(21,'board-0','dark','board'),Instance(22,'board-1','light','board')))
    return scene,dict(orb=Pose((0.,0.,-3.)))


def quality_exposure(scene,*,width,height,parameters=None,poses=None,camera_x=0.,revision=0):
    from dataclasses import replace
    frame,camera=exposure(scene,width=width,height=height,poses=poses,
                          camera_pose=Pose((camera_x,0.,0.)),revision=revision,time_s=revision/30.)
    if parameters:
        camera=replace(camera,fx_px=parameters['fx'],fy_px=parameters['fy'],cx_px=parameters['cx'],cy_px=parameters['cy'])
    return frame,camera
