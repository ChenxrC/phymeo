"""Owned, metre-frame fixtures for native dielectric acceptance and filming.

All refractors are real closed triangle geometry. No optical image compositor,
remote asset, fluid solver, texture download or image-generation input is used.
"""
import base64
import json
import math
from pathlib import Path
import struct

from phymeo_rendering.assets import DielectricMaterial, Material, Mesh
from phymeo_rendering.cameras import Camera
from phymeo_rendering.dielectric_geometry import validate_dielectric_boundary
from phymeo_rendering.mesh_data import load_mesh
from phymeo_rendering.scene import DirectionalLight, FrameKey, Instance, NodePose, Pose, SceneFrame, VisualScene


def write_mesh(root, name, positions, normals, faces):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    positions = tuple(tuple(struct.unpack('<f', struct.pack('<f', x))[0] for x in p) for p in positions)
    normals = tuple(tuple(struct.unpack('<f', struct.pack('<f', x))[0] for x in n) for n in normals)
    chunks = [struct.pack('<'+'3f'*len(positions), *(x for p in positions for x in p)),
              struct.pack('<'+'3f'*len(normals), *(x for n in normals for x in n)),
              struct.pack('<'+'3H'*len(faces), *(v for f in faces for v in f))]
    views, offset = [], 0
    for i, data in enumerate(chunks):
        views.append(dict(buffer=0, byteOffset=offset, byteLength=len(data), target=34963 if i == 2 else 34962))
        offset += len(data)
    document = dict(asset={'version':'2.0','generator':'Phymeo native dielectric authored fixture'},
        scene=0, scenes=[{'nodes':[0]}], nodes=[{'mesh':0}],
        meshes=[{'primitives':[{'attributes':{'POSITION':0,'NORMAL':1},'indices':2,'mode':4}]}],
        buffers=[{'byteLength':offset,'uri':'data:application/octet-stream;base64,'+base64.b64encode(b''.join(chunks)).decode('ascii')}],
        bufferViews=views, accessors=[
            dict(bufferView=0,componentType=5126,count=len(positions),type='VEC3',
                 min=[min(p[i] for p in positions) for i in range(3)],max=[max(p[i] for p in positions) for i in range(3)]),
            dict(bufferView=1,componentType=5126,count=len(normals),type='VEC3'),
            dict(bufferView=2,componentType=5123,count=len(faces)*3,type='SCALAR')])
    path = root/(name+'.gltf'); path.write_text(json.dumps(document,separators=(',',':')),encoding='utf-8')
    return Mesh(name, str(path.resolve()))


def box(root, name, low, high):
    """24 hard-normal vertices, eight exact topology positions, 12 outward faces."""
    a,b,c = low; x,y,z = high
    sides = [(((x,b,c),(x,y,c),(x,y,z),(x,b,z)),(1,0,0)),
             (((a,y,c),(a,b,c),(a,b,z),(a,y,z)),(-1,0,0)),
             (((x,y,c),(a,y,c),(a,y,z),(x,y,z)),(0,1,0)),
             (((a,b,c),(x,b,c),(x,b,z),(a,b,z)),(0,-1,0)),
             (((a,b,z),(x,b,z),(x,y,z),(a,y,z)),(0,0,1)),
             (((x,b,c),(a,b,c),(a,y,c),(x,y,c)),(0,0,-1))]
    positions, normals, faces = [], [], []
    for points, normal in sides:
        first = len(positions); positions.extend(points); normals.extend((normal,)*4)
        faces.extend(((first,first+1,first+2),(first,first+2,first+3)))
    mesh = write_mesh(root,name,positions,normals,faces)
    validate_dielectric_boundary(load_mesh(mesh))
    return mesh


def sphere(root, name, radius=.58, segments=48, rings=24):
    positions = [(0.,0.,radius)]
    circle = [(math.cos(2*math.pi*j/segments),math.sin(2*math.pi*j/segments)) for j in range(segments)]
    for i in range(1,rings):
        angle = math.pi*i/rings
        positions.extend((radius*math.sin(angle)*x,radius*math.sin(angle)*y,radius*math.cos(angle)) for x,y in circle)
    south = len(positions); positions.append((0.,0.,-radius))
    faces = [(0,1+j,1+(j+1)%segments) for j in range(segments)]
    for i in range(rings-2):
        top, bottom = 1+i*segments,1+(i+1)*segments
        for j in range(segments):
            k = (j+1)%segments
            faces.extend(((top+j,bottom+j,bottom+k),(top+j,bottom+k,top+k)))
    last = 1+(rings-2)*segments
    faces.extend((last+j,south,last+(j+1)%segments) for j in range(segments))
    mesh = write_mesh(root,name,positions,[tuple(x/radius for x in p) for p in positions],faces)
    validate_dielectric_boundary(load_mesh(mesh))
    return mesh


def quad(root, name, left, right, bottom, top, z, *, forward_normal=True):
    points = ((left,bottom,z),(right,bottom,z),(right,top,z),(left,top,z))
    faces = ((0,1,2),(0,2,3)) if forward_normal else ((2,1,0),(3,2,0))
    return write_mesh(root,name,points,((0,0,1 if forward_normal else -1),)*4,faces)


def exposure(scene, *, width=129, height=97, revision=0, time_s=0., camera_pose=Pose(), poses=None):
    key = FrameKey(scene.key,'authored-dielectric',0,revision,revision,'authored')
    poses = poses or {}
    nodes = tuple(NodePose(node,poses.get(node,Pose())) for node in dict.fromkeys(i.node_id for i in scene.instances))
    frame = SceneFrame(key,time_s,nodes)
    return frame, Camera('dielectric-view',key,camera_pose,width,height,100*width/129,100*width/129,width/2,height/2,.01,20.)


def slab_scene(root, *, thickness=.5, ior=1.333, attenuation_color=(1.,1.,1.), attenuation_distance=None, include_slab=True):
    slab = box(root,'slab',(-.8,-.6,-1-thickness),(.8,.6,-1.))
    board = quad(root,'board',-4,4,-3,3,-3)
    water = DielectricMaterial('water',(1.,)*3,0.,0.,ior=ior,attenuation_color=attenuation_color,attenuation_distance=attenuation_distance)
    instances = (Instance(7,'slab','water','slab'),) if include_slab else ()
    scene = VisualScene(f'slab-{thickness}-{ior}-{attenuation_color}-{attenuation_distance}-{include_slab}',(slab,board),
        (water,Material('white',(.8,)*3,0.,1.)),instances+(Instance(21,'board','white','board'),))
    return scene


def refraction_scene(root, *, include_slab=True):
    # Pixel (104,48), fx=100, cx=64.5 -> slope .4. At z=-3 the straight
    # intersection is x=1.2; Snell through a .5m n=1.5 plate gives x~1.128.
    incoming_slope = .4
    sin_t = incoming_slope/math.sqrt(1+incoming_slope**2)/1.5
    expected_x = incoming_slope*2.5+.5*sin_t/math.sqrt(1-sin_t**2)
    cut = (expected_x+incoming_slope*3)/2
    slab = box(root,'slab',(-.8,-.6,-1.5),(.8,.6,-1.))
    left = quad(root,'left',-4,cut,-3,3,-3)
    right = quad(root,'right',cut,4,-3,3,-3)
    glass = DielectricMaterial('glass',(1.,)*3,0.,0.,ior=1.5)
    instances = (Instance(7,'slab','glass','slab'),) if include_slab else ()
    return VisualScene('snell-'+str(include_slab),(slab,left,right),
        (glass,Material('green',(.005,.8,.005),0.,1.),Material('red',(.8,.005,.005),0.,1.)),
        instances+(Instance(21,'left','green','left'),Instance(22,'right','red','right')))


def nested_scene(root, *, include_bubble=True, matched_ior=True):
    outer = box(root,'outer',(-1.,-.8,-2.),(1.,.8,-1.))
    bubble = box(root,'bubble',(-.6,-.4,-1.75),(.6,.4,-1.25))
    board = quad(root,'board',-4,4,-3,3,-3)
    water_ior = 1. if matched_ior else 1.333
    water = DielectricMaterial('water',(1.,)*3,0.,0.,ior=water_ior,attenuation_color=(.25,.5,.8),attenuation_distance=1.)
    air = DielectricMaterial('air',(1.,)*3,0.,0.,ior=1.,exterior_ior=water_ior)
    instances = (Instance(7,'outer','water','outer'),)
    if include_bubble:
        instances += (Instance(8,'bubble','air','bubble'),)
    return VisualScene('nested-'+str(include_bubble)+'-'+str(matched_ior),(outer,bubble,board),
        (water,air,Material('white',(.8,)*3,0.,1.)),instances+(Instance(21,'board','white','board'),))


def offscreen_scene(root, *, include_target=True):
    slab = box(root,'slab',(-.8,-.6,-1.25),(.8,.6,-1.))
    board = quad(root,'board',-4,4,-3,3,-3)
    target = quad(root,'target',.7,1.1,-.2,.2,1.,forward_normal=False)
    objects = (Instance(7,'slab','glass','slab'),Instance(21,'board','black','board'))
    if include_target:
        objects += (Instance(32,'target','red','target'),)
    return VisualScene('offscreen-'+str(include_target),(slab,board,target),
        (DielectricMaterial('glass',(1.,)*3,0.,0.,ior=1.5),Material('black',(0.,)*3,0.,1.),Material('red',(.8,.005,.005),0.,1.)),objects,
        # L=(0,+.8,-.6): the light ray clears both the plate and the finite
        # z=-3 backboard (y=5.33 there), while illuminating the -Z red card.
        (DirectionalLight((0.,-.8,.6),(4.,4.,4.)),))


def tir_scene(root):
    """Inside n=1.5, a 60 degree center ray must reflect to the green card."""
    boundary=box(root,'boundary',(-10.,-5.,-1.),(10.,5.,1.))
    green=quad(root,'green',3.5,4.3,-.4,.4,.25,forward_normal=False)
    red=quad(root,'red',-20,20,-5,5,-1.5)
    return VisualScene('inside-tir-60-degrees',(boundary,green,red),
        (DielectricMaterial('glass',(1.,)*3,0.,0.,ior=1.5),Material('green',(.005,.8,.005),0.,1.),Material('red',(.8,.005,.005),0.,1.)),
        (Instance(7,'boundary','glass','boundary'),Instance(21,'green','green','green'),Instance(22,'red','red','red')))


def demo_scene(root):
    # Refraction uses geometric faces, so the film gets denser authored spheres
    # than the small acceptance fixtures; there is no normal-map optical cheat.
    orb = sphere(root,'orb',segments=128,rings=64)
    bubble = sphere(root,'bubble',radius=.17,segments=64,rings=32)
    positions = [[],[]]; normals = [[],[]]; faces = [[],[]]
    for iy in range(16):
        for ix in range(24):
            color=(ix+iy)%2; first=len(positions[color]); x,y=-4+ix/3,-2.5+iy/3
            positions[color].extend(((x,y,-5.),(x+1/3,y,-5.),(x+1/3,y+1/3,-5.),(x,y+1/3,-5.)))
            normals[color].extend(((0,0,1),)*4); faces[color].extend(((first,first+1,first+2),(first,first+2,first+3)))
    boards = tuple(write_mesh(root,f'checker-{i}',positions[i],normals[i],faces[i]) for i in range(2))
    water = DielectricMaterial('water',(1.,)*3,0.,0.,ior=1.333,attenuation_color=(.34,.83,.94),attenuation_distance=1.)
    glass = DielectricMaterial('glass',(1.,)*3,0.,0.,ior=1.5,attenuation_color=(.95,.985,1.),attenuation_distance=2.)
    air = DielectricMaterial('air',(1.,)*3,0.,0.,ior=1.,exterior_ior=1.333)
    scene = VisualScene('native-dielectric-demo',(orb,bubble,*boards),
        (water,glass,air,Material('dark',(.025,.045,.08),0.,1.),Material('light',(.8,.85,.9),0.,1.)),
        (Instance(7,'orb','water','water'),Instance(8,'orb','glass','glass'),Instance(9,'bubble','air','bubble'),
         Instance(21,'checker-0','dark','board'),Instance(22,'checker-1','light','board')))
    poses = dict(water=Pose((-.72,0.,-3.)),glass=Pose((.72,0.,-3.)),bubble=Pose((-.60,.08,-2.90)))
    return scene,poses
