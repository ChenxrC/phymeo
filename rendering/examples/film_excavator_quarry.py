"""Author a sixty-second DXF excavator film through Phymeo's native renderer.

Run with rendering/src and rendering/examples from codex/rendering on PYTHONPATH.
Source DXFs stay read-only. All derived meshes, textures and films go to --output.
The articulated sequence is authored kinematics, not a validated soil simulation.
"""

import argparse
import base64
import hashlib
import json
import math
import subprocess
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
import vtk
from _panda_scene import look_at, pose_matrix
from phymeo_rendering import StudioRenderer
from phymeo_rendering.assets import Material, Mesh, TextureChannel, TexturedMaterial, TextureMap
from phymeo_rendering.backends._sapien_pixels import encode_linear_image
from phymeo_rendering.cameras import Camera
from phymeo_rendering.environment import RadianceEnvironment
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest, RenderPath
from phymeo_rendering.scene import (
    DirectionalLight,
    FrameKey,
    Instance,
    NodePose,
    Pose,
    SceneFrame,
    VisualScene,
)
from phymeo_rendering.studio import StudioLighting
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import butter, sosfilt
from scipy.spatial.transform import Rotation
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

FPS = 30
cv2.setNumThreads(2)
BASE = Path(__file__).resolve().parent
_CODE = np.arange(256, dtype="f4") / 255
_LINEAR_LUT = np.where(_CODE <= 0.04045, _CODE / 12.92, ((_CODE + 0.055) / 1.055) ** 2.4)


def parse_dxf(file, cache):
    dest = cache / (file.stem + ".npz")
    if dest.exists():
        with np.load(dest) as a:
            return a["p"], a["c"]
    data = file.read_bytes().replace(b"\r\n", b"\n")
    data = data[data.index(b"0\n3DFACE\n") : data.rindex(b"0\nENDSEC")].replace(b"3DFACE", b"-999")
    blocks = []
    pos = 0
    while pos < len(data):
        stop = data.find(b"0\n-999\n", pos + 1000000)
        if stop < 0:
            stop = len(data)
        blocks.append(np.fromstring(data[pos:stop].decode("ascii"), sep=" "))
        pos = stop
    a = np.concatenate(blocks).reshape(-1, 22)
    if not (a[:, 1] == -999).all():
        raise ValueError("DXF entity format differs")
    p = a[:, [5, 7, 9, 11, 13, 15, 17, 19, 21]].reshape(-1, 3, 3).astype("f4")
    c = a[:, 3].astype("i4")
    np.savez(dest, p=p, c=c)
    return p, c


def surface(p, target=None):
    # Weld the DXF's independent face vertices before quadric simplification.
    cells = (
        np.column_stack((np.full(len(p), 3), np.arange(p.size // 3).reshape(-1, 3)))
        .ravel()
        .astype("i8")
    )
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(p.reshape(-1, 3), deep=True))
    ca = vtk.vtkCellArray()
    ca.SetCells(len(p), numpy_to_vtkIdTypeArray(cells, deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(ca)
    clean = vtk.vtkCleanPolyData()
    clean.SetInputData(poly)
    clean.SetTolerance(1e-7)
    clean.Update()
    poly = clean.GetOutput()
    if target and poly.GetNumberOfCells() > target:
        q = vtk.vtkQuadricDecimation()
        q.SetInputData(poly)
        q.SetTargetReduction(1 - target / poly.GetNumberOfCells())
        q.Update()
        poly = q.GetOutput()
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(poly)
    normals.SetFeatureAngle(45)
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.SplittingOn()
    normals.Update()
    poly = normals.GetOutput()
    v = vtk_to_numpy(poly.GetPoints().GetData()).astype("f4")
    n = vtk_to_numpy(poly.GetPointData().GetNormals()).astype("f4")
    tri = vtk_to_numpy(poly.GetPolys().GetData()).reshape(-1, 4)[:, 1:]
    return v, n, tri


def store_mesh(directory, name, p, n, t, uv=None):
    arrays = [np.asarray(p, "<f4"), np.asarray(n, "<f4"), np.asarray(t, "<u4")]
    if uv is not None:
        arrays.append(np.asarray(uv, "<f4"))
    views = []
    chunks = []
    offset = 0
    for a in arrays:
        raw = a.tobytes()
        views.append(dict(buffer=0, byteOffset=offset, byteLength=len(raw)))
        chunks.append(raw)
        offset += len(raw)
    raw = b"".join(chunks)
    attrs = {"POSITION": 0, "NORMAL": 1}
    access = [
        dict(
            bufferView=0,
            componentType=5126,
            type="VEC3",
            count=len(p),
            min=np.min(p, 0).tolist(),
            max=np.max(p, 0).tolist(),
        ),
        dict(bufferView=1, componentType=5126, type="VEC3", count=len(n)),
        dict(bufferView=2, componentType=5125, type="SCALAR", count=np.size(t)),
    ]
    if uv is not None:
        attrs["TEXCOORD_0"] = 3
        access.append(dict(bufferView=3, componentType=5126, type="VEC2", count=len(p)))
    doc = dict(
        asset={"version": "2.0"},
        scene=0,
        scenes=[{"nodes": [0]}],
        nodes=[{"mesh": 0}],
        meshes=[{"primitives": [dict(attributes=attrs, indices=2, mode=4)]}],
        buffers=[
            dict(
                byteLength=len(raw),
                uri="data:application/octet-stream;base64," + base64.b64encode(raw).decode(),
            )
        ],
        bufferViews=views,
        accessors=access,
    )
    file = directory / (name + ".gltf")
    file.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    return Mesh(name, file.as_uri())


def texture(file):
    return TextureMap(file.as_uri(), hashlib.sha256(file.read_bytes()).hexdigest())


def rx(a):
    return Rotation.from_euler("x", a, degrees=True).as_matrix()


def rz(a):
    return Rotation.from_euler("z", a, degrees=True).as_matrix()


def pose(R=np.eye(3), p=(0, 0, 0)):
    return Pose(tuple(map(float, p)), tuple(map(float, Rotation.from_matrix(R).as_quat())))


def transform(R, p, x):
    return np.asarray(p) + R @ np.asarray(x)


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (x * 6 - 15) + 10)


class Set:
    def __init__(self, cache):
        self.cache = cache
        self.meshes = []
        self.materials = []
        self.instances = []
        self.serial = 0

    def add(self, name, p, n, t, mat, node, uv=None):
        if mat.id not in {m.id for m in self.materials}:
            self.materials.append(mat)
        # Keep every glTF under the public 65,536 vertex/triangle bound.
        for k in range(0, len(t), 18000):
            tris = t[k : k + 18000]
            used, idx = np.unique(tris.ravel(), return_inverse=True)
            mesh = store_mesh(
                self.cache,
                f"{name}-{k // 18000}",
                p[used],
                n[used],
                idx.reshape(-1, 3),
                None if uv is None else uv[used],
            )
            self.meshes.append(mesh)
            self.serial += 1
            self.instances.append(Instance(self.serial, mesh.id, mat.id, node))

    def triangles(self, name, p, mat, node):
        v, n, t = surface(np.asarray(p, "f4"))
        self.add(name, v, n, t, mat, node)

    def box(self, name, low, high, mat, node):
        x0, y0, z0 = low
        x1, y1, z1 = high
        v = np.array(
            [
                [x0, y0, z0],
                [x1, y0, z0],
                [x1, y1, z0],
                [x0, y1, z0],
                [x0, y0, z1],
                [x1, y0, z1],
                [x1, y1, z1],
                [x0, y1, z1],
            ],
            "f4",
        )
        f = np.array(
            [
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [1, 2, 6],
                [1, 6, 5],
                [2, 3, 7],
                [2, 7, 6],
                [3, 0, 4],
                [3, 4, 7],
            ]
        )
        self.triangles(name, v[f], mat, node)


def build(args):
    cache = args.output / "cache"
    cache.mkdir(exist_ok=True, parents=True)
    s = Set(cache)
    paint = Material("ochre-enamel", (0.72, 0.35, 0.018), 0.32, 0.27)
    black = Material("cast-dark-steel", (0.035, 0.042, 0.048), 0.78, 0.39)
    chrome = Material("polished-cylinder", (0.62, 0.67, 0.71), 1.0, 0.075)
    rubber = Material("tracks", (0.052, 0.058, 0.063), 0.75, 0.54)
    window = Material("smoked-reflective-glass", (0.12, 0.19, 0.23), 1.0, 0.08)
    report = []
    for file in sorted((args.source / "resources/excavator/Visualizers").glob("*.dxf")):
        raw, col = parse_dxf(file, BASE)
        for color in np.unique(col):
            name = f"{file.stem}-c{color}"
            dest = cache / (name + ".npz")
            if dest.exists():
                with np.load(dest) as a:
                    v, n, t = a["v"], a["n"], a["t"]
            else:
                part = raw[col == color]
                print("Preparing", name, len(part), flush=True)
                v, n, t = surface(part, 180000 if file.stem == "dipan01" else None)
                np.savez(dest, v=v, n=n, t=t)
            material = (
                rubber if file.stem == "dipan01" else chrome if int(color) in (33, 135) else paint
            )
            if file.stem.startswith("Group") and int(color) == 153:
                material = black
            s.add(name, v, n, t, material, file.stem)
            report.append(
                dict(
                    part=file.stem,
                    color=int(color),
                    source_triangles=int((col == color).sum()),
                    film_triangles=len(t),
                    bounds=[v.min(0).tolist(), v.max(0).tolist()],
                )
            )
    # The supplied set has no enclosed cab/counterweight: authored display trim.
    s.box("engine-cover", (-1.61, 0.7, 1.35), (1.61, 2.65, 2.65), paint, "house")
    s.box("engine-roof", (-1.5, 0.8, 2.65), (1.5, 2.5, 2.77), black, "house")
    s.box("cab-shell", (-1.65, -2.12, 1.4), (-0.37, 0.22, 3.87), black, "house")
    s.box("cab-glass-front", (-1.58, -2.135, 1.95), (-0.45, -2.12, 3.67), window, "house")
    s.box("cab-glass-side", (-1.668, -1.95, 2.02), (-1.65, 0.04, 3.65), window, "house")
    s.box("cab-roof", (-1.76, -2.22, 3.85), (-0.27, 0.32, 3.99), paint, "house")
    for y in (-1.88, -0.15):
        s.box("cab-pillar" + str(y), (-1.71, y, 1.85), (-1.62, y + 0.075, 3.9), paint, "house")
    for k in range(12):
        s.box(
            "engine-vent" + str(k),
            (-1.64, 0.8 + k * 0.13, 1.72),
            (-1.615, 0.85 + k * 0.13, 2.42),
            black,
            "house",
        )
    # Real scanned 2 m rocky ground, gently displaced away from the track footprint.
    diff = cache / "dry-rocks.jpg"
    rough = BASE / "rough.jpg"
    normal = cache / "soft-rock-normal.png"
    original = np.asarray(Image.open(BASE / "diff.jpg").convert("RGB"), dtype="f4") / 255
    luma = original @ np.array([0.2126, 0.7152, 0.0722], dtype="f4")
    value = np.clip(0.78 + 0.30 * (luma / np.mean(luma) - 1), 0.45, 1.12)
    Image.fromarray(np.uint8(np.clip(value[:, :, None] * np.array([205, 189, 160]), 0, 255))).save(
        diff, quality=97
    )
    a = np.asarray(Image.open(BASE / "nor_gl.jpg").convert("RGB"), dtype="f4") / 127.5 - 1
    a[:, :, :2] *= 0.28
    a /= np.maximum(1e-6, np.linalg.norm(a, axis=2, keepdims=True))
    Image.fromarray(np.uint8((a + 1) * 127.5)).save(normal)
    ground = TexturedMaterial(
        "scanned-quarry-ground",
        (0.82, 0.82, 0.82),
        0.0,
        0.92,
        base_color_map=texture(diff),
        roughness_map=TextureChannel(texture(rough)),
        normal_map=texture(normal),
    )
    g = np.linspace(-75, 75, 151)
    x, y = np.meshgrid(g, g)
    z = -0.025 + 0.028 * (np.sin(0.61 * x) * np.sin(0.53 * y) + 0.5 * np.sin(1.7 * x + 0.7 * y)) * (
        1 - np.exp(-(x * x + y * y) / 80)
    )
    v = np.column_stack((x.ravel(), y.ravel(), z.ravel())).astype("f4")
    n = np.tile([0.0, 0.0, 1.0], (len(v), 1))
    a = np.arange(150 * 151).reshape(150, 151)[:, :150].ravel()
    t = np.concatenate(
        (np.column_stack((a, a + 1, a + 152)), np.column_stack((a, a + 152, a + 151)))
    )
    s.add("terrain", v, n, t, ground, "terrain", v[:, :2] / 5.0)
    # A few scattered rocks use the same scanned map and remain clear of motion.
    rng = np.random.default_rng(17)
    rockmat = Material("quarry-rock", (0.21, 0.17, 0.12), 0.0, 0.94)
    for k in range(14):
        angle = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(12, 28)
        center = (r * math.cos(angle), r * math.sin(angle), -0.04)
        source = vtk.vtkSphereSource()
        source.SetThetaResolution(9)
        source.SetPhiResolution(6)
        source.Update()
        poly = source.GetOutput()
        v = vtk_to_numpy(poly.GetPoints().GetData()).copy()
        v *= rng.uniform(0.2, 1.0) * np.array([1.4, 1.0, 0.65])
        v += center
        n = vtk_to_numpy(poly.GetPointData().GetNormals())
        t = vtk_to_numpy(poly.GetPolys().GetData()).reshape(-1, 4)[:, 1:]
        s.add("stone" + str(k), v, n, t, rockmat, "terrain")
    sun = np.array([-0.56, -0.78, -0.275])
    sun /= np.linalg.norm(sun)
    scene = VisualScene(
        "excavator-quarry-film-v1",
        tuple(s.meshes),
        tuple(s.materials),
        tuple(s.instances),
        (DirectionalLight(tuple(sun), (1.65, 1.25, 0.82)),),
    )
    (args.output / "geometry.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return scene, report


BOOM_ROOT = np.array([0.0, 3.43, -0.70])
BOOM_END = np.array([0.0, -3.83, -0.73])
STICK_ROOT = np.array([0.0, 1.76, 0.86])
STICK_END = np.array([0.0, -2.15, -0.36])


def movement(t):
    # A continuous, slow lift, curl, slew and return; all shots share one timeline.
    lift = float(smooth((t - 13) / 13) - 0.75 * smooth((t - 39) / 16))
    slew = 48 * float(smooth((t - 25) / 15)) - 24 * float(smooth((t - 46) / 13))
    root = np.array([0.0, -1.05, 2.16])
    house = rz(slew)
    br = rx(-17 - 24 * lift)
    bp = root - br @ BOOM_ROOT
    elbow = transform(br, bp, BOOM_END)
    sr = rx(53 - 37 * lift)
    sp = elbow - sr @ STICK_ROOT
    wrist = transform(sr, sp, STICK_END)
    kr = rx(-20 + 48 * lift)
    kp = wrist - kr @ np.array([0.0, 0.50, 0.80])
    results = {
        "terrain": pose(),
        "dipan01": pose(p=(0.0, 0.0, 0.80)),
        "dipan02": pose(house, (0, 0, 1.36)),
        "house": pose(house),
    }

    def upper(name, R, p):
        results[name] = pose(house @ R, house @ p)

    upper("zhuandongbi01", br, bp)
    upper("zhuandongbi02", sr, sp)
    upper("zhuandongchan", kr, kp)

    # Attach barrel and chrome piston to the same two moving pin locations.
    def actuator(barrel, rod, A, B, origin_a, origin_b):
        A = np.array(A)
        B = np.array(B)
        vec = B - A
        vec /= np.linalg.norm(vec)
        for name, anchor, direction in ((barrel, A, vec), (rod, B, -vec)):
            src = np.array(origin_a if name == barrel else origin_b)
            # Source eye location and source axial direction measured from DXFs.
            if name == "Group2":
                direction_source = np.array([0.0, -1.0, 0.67])
            elif name == "Group6":
                direction_source = np.array([0.0, 1.0, -0.70])
            elif name == "Group7":
                direction_source = np.array([0.0, -1.0, -0.05])
            elif name == "Group4":
                direction_source = np.array([0.0, 1.0, 0.08])
            elif name == "Group9":
                direction_source = np.array([0.0, -1.0, -0.58])
            else:
                direction_source = np.array([0.0, 1.0, 0.58])
            angle = math.atan2(direction[2], direction[1]) - math.atan2(
                direction_source[2], direction_source[1]
            )
            R = rx(math.degrees(angle))
            upper(name, R, anchor - R @ src)

    actuator(
        "Group2",
        "Group6",
        (0, -1.7, 1.85),
        transform(br, bp, (0, 0.1, 0.1)),
        (0, 1.0, -0.7),
        (0, -0.92, 0.68),
    )
    actuator(
        "Group7",
        "Group4",
        transform(br, bp, (0, 0.0, 1.25)),
        transform(sr, sp, (0, 0.65, 0.65)),
        (0, 1.07, 0.06),
        (0, -1.16, -0.05),
    )
    actuator(
        "Group9",
        "Group10",
        transform(sr, sp, (0, 1.8, 1.0)),
        transform(sr, sp, (0, -1.6, 0.3)),
        (0, 1.10, 0.64),
        (0, -1.02, -0.59),
    )
    upper("Group11", kr, wrist - kr @ np.array([0, -0.37, -0.14]))
    upper("Group12", sr, wrist - sr @ np.array([0, -0.24, -0.44]))
    return tuple(NodePose(n, p) for n, p in results.items()), house @ elbow, house @ wrist, slew


def camera(frame, t, width, height):
    _, elbow, wrist, slew = movement(t)
    if t < 10:
        u = float(smooth(t / 10))
        eye = (10.6 + 1.2 * u, -14.6 - 1.0 * u, 1.4 + 3.0 * u)
        target = (0, -3.6, 2.5)
        fov = 43
    elif t < 18:
        u = (t - 10) / 8
        eye = (5.4, 2.5 - 5 * u, 1.20 - 0.25 * u)
        target = (1.4, -0.1, 0.80)
        fov = 44
    elif t < 28:
        u = (t - 18) / 10
        eye = (10, -10 - 3 * u, 6.0 + 2 * u)
        target = 0.55 * elbow + 0.45 * np.array([0, -1, 2.5])
        fov = 46
    elif t < 40:
        u = float(smooth((t - 28) / 12))
        eye = rz(slew) @ np.array([12 + u, -12, 5.5 - 1.3 * u])
        target = rz(slew) @ np.array([0, -4, 3.0])
        fov = 45
    elif t < 49:
        u = (t - 40) / 9
        eye = rz(slew) @ np.array([-5.5 + u, -6.0, 4.1 + 0.5 * u])
        target = rz(slew) @ np.array([-0.5, -0.7, 2.6])
        fov = 40
    else:
        u = float(smooth((t - 49) / 11))
        angle = math.radians(-18 + 110 * u)
        target = rz(slew) @ np.array([0.0, -3.5, 2.7])
        eye = np.array(target) + np.array([17 * math.cos(angle), 17 * math.sin(angle), 5 + 6 * u])
        fov = 44
    focal = height / 2 / math.tan(math.radians(fov / 2))
    return Camera(
        "film-camera",
        frame.key,
        look_at(eye, target, (0, 0, 1)),
        width,
        height,
        focal,
        focal,
        width / 2,
        height / 2,
        0.05,
        250.0,
    )


def lighting(args):
    hdr = cv2.imread(str(BASE / "quarry_01_2k.hdr"), -1)
    # Preserve the photographic sky; represent its unresolved solar disc with a
    # directional emitter, within the renderer's declared <=100 radiance ABI.
    local = args.output / "cache/quarry_lighting.hdr"
    cv2.imwrite(str(local), np.minimum(hdr, 40.0))
    env = RadianceEnvironment(
        local.as_uri(),
        hashlib.sha256(local.read_bytes()).hexdigest(),
        strength=1.0,
        yaw_degrees=0.0,
        face_size=256,
    )
    return StudioLighting(
        center_m=(0, -2, 2),
        scale_m=6.0,
        panel_strength=0.024,
        panel_size_scale=1.4,
        environment_map=env,
    )


def photograph(camera, panorama):
    # Rotate the same real panorama with each pinhole camera, never a fixed 2D plate.
    xx = (np.arange(camera.width, dtype="f4") + 0.5 - camera.cx_px) / camera.fx_px
    yy = -(np.arange(camera.height, dtype="f4") + 0.5 - camera.cy_px) / camera.fy_px
    R = pose_matrix(camera.world_pose)[:3, :3].astype("f4")
    x = xx[None, :]
    y = yy[:, None]
    a = x * R[0, 0] + y * R[0, 1] - R[0, 2]
    b = x * R[1, 0] + y * R[1, 1] - R[1, 2]
    c = x * R[2, 0] + y * R[2, 1] - R[2, 2]
    longitude = np.arctan2(b, a)
    latitude = np.arctan2(c, np.hypot(a, b))
    h, w = panorama.shape[:2]
    u = ((longitude / (2 * np.pi) + 0.5) * w - 0.5).astype("f4")
    v = ((0.5 - latitude / np.pi) * h - 0.5).astype("f4")
    return cv2.remap(panorama, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def finish(native, cam, panorama, output_size, t, terrain_ids):
    planes = {p.channel: p.data for p in native.planes}
    rgb = np.frombuffer(planes[Channel.RGB], np.uint8).reshape(cam.height, cam.width, 3).copy()
    ids = np.frombuffer(planes[Channel.INSTANCE_ID], "<u4").reshape(cam.height, cam.width)
    bg = photograph(cam, panorama)
    depth = np.frombuffer(planes[Channel.FORWARD_DEPTH], "<f4").reshape(cam.height, cam.width)
    weight = smooth((depth - 18) / 32).astype("f4") * np.isin(ids, terrain_ids)
    weight = np.nan_to_num(weight, nan=0)
    weight[ids == 0] = 1
    rgb = cv2.blendLinear(rgb, bg, 1 - weight, weight)
    # Area reduction in linear display light preserves narrow rods and track edges.
    x = cv2.LUT(rgb, _LINEAR_LUT)
    x = cv2.resize(x, output_size, interpolation=cv2.INTER_AREA)
    # Very restrained highlight diffusion, without hiding geometry detail.
    bright = np.maximum(x - 0.78, 0)
    x = np.clip(x + 0.07 * cv2.GaussianBlur(bright, (0, 0), 7), 0, 1)
    x = np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)
    image = Image.fromarray(np.uint8(np.clip(x * 255 + 0.5, 0, 255)))
    w, h = output_size
    fontfile = Path("C:/Windows/Fonts/bahnschrift.ttf")
    if not fontfile.exists():
        fontfile = Path("C:/Windows/Fonts/arial.ttf")
    if t < 5:
        opacity = min(1, t / 1.2, (5 - t) / 1.0)
        opacity = max(0, opacity)
        overlay = Image.new("RGBA", image.size)
        d = ImageDraw.Draw(overlay)
        font = ImageFont.truetype(str(fontfile), round(w * 0.026))
        small = ImageFont.truetype(str(fontfile), round(w * 0.009))
        d.text(
            (w * 0.065, h * 0.79),
            "EARTH IN MOTION",
            font=font,
            fill=(244, 235, 212, int(255 * opacity)),
        )
        d.text(
            (w * 0.067, h * 0.85),
            "EXCAVATOR   /   QUARRY AT DUSK",
            font=small,
            fill=(244, 235, 212, int(210 * opacity)),
        )
        image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    if t > 56:
        overlay = Image.new("RGBA", image.size)
        d = ImageDraw.Draw(overlay)
        font = ImageFont.truetype(str(fontfile), round(w * 0.018))
        d.text(
            (w * 0.065, h * 0.87),
            "PHY MEO",
            font=font,
            fill=(245, 238, 218, int(220 * min(1, t - 56))),
        )
        image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    return image, dict(visible_pixels=int((ids != 0).sum()), coverage=float((ids != 0).mean()))


def sound(output):
    sr = 48000
    t = np.arange(60 * sr, dtype="f8") / sr
    rng = np.random.default_rng(20261127)
    power = 0.5 + 0.5 * np.sin(np.pi * np.clip((t - 12) / 38, 0, 1)) ** 2
    engine = (
        (
            np.sin(2 * np.pi * 42 * t + 0.8 * np.sin(2 * np.pi * 0.38 * t))
            + 0.38 * np.sin(2 * np.pi * 84 * t)
            + 0.2 * np.sin(2 * np.pi * 126 * t)
        )
        * 0.12
        * power
    )
    wind = sosfilt(butter(2, 500, fs=sr, output="sos"), rng.normal(size=len(t))) * 0.05
    hydraulic = (
        sosfilt(
            butter(2, [800, 2400], btype="bandpass", fs=sr, output="sos"), rng.normal(size=len(t))
        )
        * 0.018
        * np.sin(np.pi * np.clip((t - 14) / 25, 0, 1)) ** 2
    )
    a = engine + wind + hydraulic
    for cut in (10, 18, 28, 40, 49):
        z = t - cut
        env = np.where(z >= 0, np.exp(-np.maximum(z, 0) * 5), 0)
        a += 0.10 * env * np.sin(2 * np.pi * (60 * z - 10 * z * z))
    a *= np.minimum(1, t / 2) * np.minimum(1, (60 - t) / 2)
    a = np.clip(a, -0.95, 0.95)
    file = output / "sound-design.wav"
    with wave.open(str(file), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes((a * 32767).astype("<i2").tobytes())
    return file


def run(args):
    global BASE
    if args.assets is not None:
        BASE = args.assets.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    scene, geo = build(args)
    print(
        "Scene ready",
        len(scene.instances),
        "instances",
        sum(x["film_triangles"] for x in geo),
        "film triangles from source parts",
        flush=True,
    )
    renderer = StudioRenderer(
        library_path=args.library,
        shader_directory=args.library.parent,
        device_index=args.device,
        size=(args.width, args.height),
        studio=lighting(args),
        exposure=1.3,
        panel_samples=64,
        validation=False,
        profile="strict",
        reflection_mode="single_bounce",
    )
    panorama = cv2.cvtColor(cv2.imread(str(BASE / "quarry_01_4k.hdr"), -1), cv2.COLOR_BGR2RGB)
    panorama = np.frombuffer(
        encode_linear_image(panorama, exposure=1.3, display_transform="pbr-neutral"), np.uint8
    ).reshape(*panorama.shape)
    checks = [0, 5, 10.5, 17, 21, 27, 32, 39, 43, 48, 52, 59]
    indices = [int(t * FPS) for t in checks] if args.preview else list(range(args.start, args.end))
    size = (args.width, args.height)
    fine = (round(args.width * args.scale), round(args.height * args.scale))
    reports = []
    terrain_ids = [i.id for i in scene.instances if i.node_id == "terrain"]
    movie = args.output / f"take-{args.start:04d}-%03d.mp4"
    pipe = None
    if not args.preview:
        command = [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            f"{size[0]}x{size[1]}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-preset",
            "medium",
            "-threads",
            "4",
            "-x264-params",
            "rc-lookahead=20",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "150",
            "-keyint_min",
            "150",
            "-sc_threshold",
            "0",
            "-f",
            "segment",
            "-segment_time",
            "5",
            "-segment_time_delta",
            "0.016667",
            "-reset_timestamps",
            "1",
            "-segment_start_number",
            "0",
            str(movie),
        ]
        pipe = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        with (
            closing(renderer.open_scene(scene)) as session,
            ThreadPoolExecutor(max_workers=1) as jobs,
        ):

            def publish(item):
                i, t, tick, future = item
                image, info = future.result()
                if pipe:
                    pipe.stdin.write(image.tobytes())
                if args.preview or i % 150 == 0 or i == args.end - 1:
                    image.save(args.output / f"frame-{i:04d}.jpg", quality=96)
                if args.preview or i % 30 == 0 or i == args.end - 1:
                    reports.append(
                        dict(frame=i, time_s=t, capture_finish_s=time.perf_counter() - tick, **info)
                    )
                    print(json.dumps(reports[-1]), flush=True)

            pending = None
            for i in indices:
                t = i / FPS
                key = FrameKey(scene.key, "quarry", 0, i, i, "authored")
                nodes, _, _, _ = movement(t)
                frame = SceneFrame(key, t, nodes)
                cam = camera(frame, t, *fine)
                tick = time.perf_counter()
                capture = session.capture(
                    frame,
                    CaptureRequest(
                        cam,
                        RenderPath.RASTER,
                        (Channel.RGB, Channel.INSTANCE_ID, Channel.FORWARD_DEPTH),
                    ),
                )
                # Capture owns immutable host bytes. Only this thread calls Vulkan;
                # the worker processes the previous exposure while GPU captures next.
                if pending is not None:
                    publish(pending)
                pending = (
                    i,
                    t,
                    tick,
                    jobs.submit(finish, capture, cam, panorama, size, t, terrain_ids),
                )
            if pending is not None:
                publish(pending)
            diag = session.diagnostics()
    finally:
        if pipe:
            pipe.stdin.close()
            if pipe.wait() != 0:
                raise RuntimeError("FFmpeg failed")
    report = dict(
        branch="codex/rendering",
        renderer="Phymeo StudioRenderer / native Vulkan",
        mode="preview" if args.preview else "film",
        size=size,
        render_size=fine,
        fps=FPS,
        seconds=(args.end - args.start) / FPS,
        source=str(args.source),
        source_parts=13,
        geometry=geo,
        shots=reports,
        diagnostics=diag,
        elapsed_s=time.perf_counter() - started,
        motion="Authored joint-pivot kinematics; no soil/contact simulation",
        added_geometry="Authored cab, counterweight, engine grilles and rocks; source DXFs unmodified",
        environment="https://polyhaven.com/a/quarry_01",
        ground="https://polyhaven.com/a/aerial_rocks_02",
        sound="Procedural engine/hydraulic/ambient sound design, no third-party recording",
    )
    (
        args.output / ("preview.json" if args.preview else f"render-{args.start}-{args.end}.json")
    ).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    if args.preview:
        thumbs = []
        for i in indices:
            im = Image.open(args.output / f"frame-{i:04d}.jpg")
            im.thumbnail((480, 270))
            thumbs.append((i, im.copy()))
        board = Image.new("RGB", (1440, 4 * 300), (20, 24, 28))
        d = ImageDraw.Draw(board)
        for k, (i, im) in enumerate(thumbs):
            x = k % 3 * 480
            y = k // 3 * 300
            board.paste(im, (x, y))
            d.text((x + 10, y + 274), f"{i / FPS:.1f} s", fill="white")
        board.save(args.output / "contact-sheet.jpg", quality=95)
    print("Completed", args.output, flush=True)


def finalize(output):
    """Verify all frames, join saved segments and add procedural sound."""
    output = output.resolve()
    order = output / "assembly-order.json"
    segments = (
        [output / name for name in json.loads(order.read_text(encoding="utf-8"))]
        if order.exists()
        else sorted(output.glob("take-*.mp4"))
    )
    if not segments:
        raise ValueError("No completed film segments")
    evidence = []
    for file in segments:
        raw = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames,width,height,r_frame_rate,duration",
                "-of",
                "json",
                str(file),
            ]
        )
        info = json.loads(raw)["streams"][0]
        if int(info["nb_read_frames"]) <= 0 or (
            info["width"],
            info["height"],
            info["r_frame_rate"],
        ) != (1920, 1080, "30/1"):
            raise ValueError((file, info))
        evidence.append(
            dict(file=file.name, sha256=hashlib.sha256(file.read_bytes()).hexdigest(), **info)
        )
    if sum(int(x["nb_read_frames"]) for x in evidence) != 1800:
        raise ValueError("Expected exactly 1,800 input frames")
    playlist = output / "segments.txt"
    playlist.write_text(
        "".join("file '" + f.as_posix() + "'\n" for f in segments), encoding="utf-8"
    )
    track = sound(output)
    final = output / "挖掘机_黄昏采石场_60秒_1080p.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(playlist),
            "-i",
            str(track),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-vf",
            "setpts=N/(30*TB),fade=t=out:st=59:d=1",
            "-r",
            "30",
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-preset",
            "medium",
            "-threads",
            "4",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "smpte170m",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "iec61966-2-1",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-t",
            "60",
            "-movflags",
            "+faststart",
            str(final),
        ],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(final), "-f", "null", "-"],
        check=True,
    )
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,codec_type,nb_read_frames,width,height,r_frame_rate,duration:format=duration,size",
            "-of",
            "json",
            str(final),
        ]
    )
    info = json.loads(raw)
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    if int(video["nb_read_frames"]) != 1800 or abs(float(info["format"]["duration"]) - 60) > 0.05:
        raise ValueError(info)
    # Decode actual movie frames, rather than reusing the pre-encoding previews.
    frames = [15, 165, 330, 510, 660, 840, 990, 1170, 1320, 1440, 1590, 1755]
    board = Image.new("RGB", (1440, 1200), (18, 23, 28))
    draw = ImageDraw.Draw(board)
    for k, i in enumerate(frames):
        data = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-ss",
                str(i / FPS),
                "-i",
                str(final),
                "-frames:v",
                "1",
                "-vf",
                "scale=480:270",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ]
        )
        image = Image.frombytes("RGB", (480, 270), data)
        x = k % 3 * 480
        y = k // 3 * 300
        board.paste(image, (x, y))
        draw.text((x + 12, y + 276), f"{i / FPS:.1f} s", fill=(235, 231, 220))
    board.save(output / "成片镜头总览.jpg", quality=96)
    poster = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-ss",
            "31",
            "-i",
            str(final),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "pipe:1",
        ]
    )
    (output / "成片预览.png").write_bytes(poster)
    report = dict(
        file=final.name,
        sha256=hashlib.sha256(final.read_bytes()).hexdigest(),
        segments=evidence,
        probe=info,
        full_decode="passed",
        motion="authored articulated presentation, not soil/contact dynamics",
        environment={
            "url": "https://polyhaven.com/a/quarry_01",
            "license": "CC0",
            "author": "Sergej Majboroda",
        },
        ground={"url": "https://polyhaven.com/a/aerial_rocks_02", "license": "CC0"},
        audio="procedural sound design",
        source_dxfs_unmodified=True,
    )
    (output / "交付核验.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--assets", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--library", type=Path)
    p.add_argument("--device", type=int, default=1)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--finalize", action="store_true")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--scale", type=float, default=1.5)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=1800)
    args = p.parse_args()
    if args.finalize:
        finalize(args.output)
    elif args.source is None or args.library is None:
        p.error("--source and --library are required to render")
    else:
        run(args)
