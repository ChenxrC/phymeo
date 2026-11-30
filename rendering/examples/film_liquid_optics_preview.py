"""Experimental display-linear water/bubble pass over actual native captures.

This is an example-only optical compositor, not a public transparent Material,
spectral path tracer or fluid solver. Native depth/ID remain opaque-base sensors.
"""

import argparse
import hashlib
import json
import math
import subprocess
import time
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
from _panda_scene import look_at, pose_matrix, write_mesh
from phymeo_rendering import StudioRenderer
from phymeo_rendering.assets import Material, TexturedMaterial, TextureMap
from phymeo_rendering.cameras import Camera
from phymeo_rendering.environment import RadianceEnvironment
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest, RenderPath
from phymeo_rendering.scene import FrameKey, Instance, NodePose, Pose, SceneFrame, VisualScene
from phymeo_rendering.studio import StudioLighting
from PIL import Image, ImageDraw, ImageFont

FPS = 30
RADIUS = 0.81
WATER = 0.165
FLOOR = 0.025
cv2.setNumThreads(2)
_V = np.arange(256, dtype="f4") / 255
_LINEAR = np.where(_V <= 0.04045, _V / 12.92, ((_V + 0.055) / 1.055) ** 2.4)


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-10)


def refract(d, n, n1, n2):
    """Normal points into incident medium. Exact unpolarized dielectric Fresnel."""
    ci = np.clip(-np.sum(d * n, axis=-1), 0, 1)
    eta = n1 / n2
    st2 = eta * eta * np.maximum(0, 1 - ci * ci)
    tir = st2 > 1
    ct = np.sqrt(np.maximum(0, 1 - st2))
    out = eta * d + (eta * ci - ct)[..., None] * n
    rs = (n1 * ci - n2 * ct) / np.maximum(n1 * ci + n2 * ct, 1e-9)
    rp = (n2 * ci - n1 * ct) / np.maximum(n2 * ci + n1 * ct, 1e-9)
    F = np.where(tir, 1, (rs * rs + rp * rp) * 0.5)
    return out, F, tir


def reflect(d, n):
    return d - 2 * np.sum(d * n, axis=-1, keepdims=True) * n


def thinfilm(cosine, thickness_nm):
    """Three representative RGB wavelengths, symmetric air/water-film/air stack."""
    c = np.clip(cosine, 0, 1)
    ct = np.sqrt(1 - (1 - c * c) / 1.333**2)
    rs = (c - 1.333 * ct) / np.maximum(c + 1.333 * ct, 1e-8)
    rp = (1.333 * c - ct) / np.maximum(1.333 * c + ct, 1e-8)
    phase = (
        4
        * np.pi
        * 1.333
        * thickness_nm[..., None]
        * ct[..., None]
        / np.array([650.0, 530.0, 460.0], dtype="f4")
    )
    q = 1 - np.cos(phase)
    answer = 0
    for r in (rs * rs, rp * rp):
        r = r[..., None]
        answer = answer + 0.5 * (2 * r * q / np.maximum((1 - r) ** 2 + 2 * r * q, 1e-8))
    return np.clip(answer, 0, 1)


def waves(x, y, t):
    r = np.sqrt((x - 0.18) ** 2 + (y - 0.06) ** 2 + 1e-5)
    phase = 34 * r - 5 * t
    decay = np.exp(-2.8 * r)
    h = (
        WATER
        + 0.006 * np.sin(9 * x - 1.8 * t) * np.cos(7 * y + 1.2 * t)
        + 0.0035 * np.sin(phase) * decay
    )
    radial = 0.0035 * decay * (34 * np.cos(phase) - 2.8 * np.sin(phase))
    hx = 0.054 * np.cos(9 * x - 1.8 * t) * np.cos(7 * y + 1.2 * t) + radial * (x - 0.18) / r
    hy = -0.042 * np.sin(9 * x - 1.8 * t) * np.sin(7 * y + 1.2 * t) + radial * (y - 0.06) / r
    return h, hx, hy


def lathe(directory, name, profile, sides=192):
    p = []
    n = []
    tri = []
    for j in range(len(profile) - 1):
        r0, z0 = profile[j]
        r1, z1 = profile[j + 1]
        length = max(1e-9, math.hypot(r1 - r0, z1 - z0))
        for k in range(sides):
            a = 2 * np.pi * k / sides
            b = 2 * np.pi * (k + 1) / sides
            start = len(p)
            for r, z, angle in ((r0, z0, a), (r0, z0, b), (r1, z1, b), (r1, z1, a)):
                p.append((r * np.cos(angle), r * np.sin(angle), z))
                n.append(
                    (
                        (z1 - z0) * np.cos(angle) / length,
                        (z1 - z0) * np.sin(angle) / length,
                        (r0 - r1) / length,
                    )
                )
            tri.extend(((start, start + 1, start + 2), (start, start + 2, start + 3)))
    return write_mesh(directory, name, p, n, tri)


def disk(directory, name, r, z, segments=192):
    a = np.linspace(0, 2 * np.pi, segments + 1)[:-1]
    p = np.vstack(([0, 0, z], np.column_stack((r * np.cos(a), r * np.sin(a), np.full_like(a, z)))))
    tri = np.column_stack(
        (np.zeros(segments, int), np.arange(segments) + 1, np.roll(np.arange(segments) + 1, -1))
    )
    return write_mesh(
        directory, name, p, np.tile([0, 0, 1], (len(p), 1)), tri, texcoords=p[:, :2] / (2 * r) + 0.5
    )


def sphere(directory, name):
    p = []
    n = []
    tri = []
    sides = 64
    rows = 32
    for j in range(rows + 1):
        theta = np.pi * j / rows
        for k in range(sides + 1):
            phi = 2 * np.pi * k / sides
            v = (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))
            p.append(v)
            n.append(v)
    for j in range(rows):
        for k in range(sides):
            a = j * (sides + 1) + k
            b = a + sides + 1
            if j > 0:
                tri.append((a, a + 1, b))
            if j < rows - 1:
                tri.append((a + 1, b + 1, b))
    return np.asarray(p, "f4"), np.asarray(n, "f4"), np.asarray(tri)


def resources(directory):
    h, w = 512, 1024
    longitude = (np.arange(w, dtype="f4") + 0.5) / w * 2 * np.pi - np.pi
    latitude = np.pi / 2 - (np.arange(h, dtype="f4") + 0.5) / h * np.pi
    a, b = np.meshgrid(longitude, latitude)
    hdr = np.ones((h, w, 3), "f4") * np.array([0.025, 0.035, 0.05], dtype="f4")
    for lon, lat, ww, hh, color in (
        (-1.1, 0.65, 0.26, 0.52, (12, 12, 12)),
        (1.8, 0.48, 0.14, 0.75, (0.8, 6, 9)),
        (0.1, 0.85, 0.44, 0.16, (7, 4, 1.8)),
        (-2.3, 0.15, 0.15, 0.85, (7, 7, 8)),
    ):
        delta = (a - lon + np.pi) % (2 * np.pi) - np.pi
        shape = np.exp(-((delta / ww) ** 8 + ((b - lat) / hh) ** 8))
        hdr += shape[:, :, None] * np.array(color, dtype="f4")
    env = directory / "studio-optics.hdr"
    cv2.imwrite(str(env), hdr[:, :, ::-1])
    size = 768
    y, x = np.mgrid[:size, :size]
    u = x / size
    v = y / size
    # Fine lines provide a visible witness of the refracted coordinate lookup.
    lines = (np.minimum(u % (0.125), 0.125 - u % (0.125)) < 0.0022) | (
        np.minimum(v % (0.125), 0.125 - v % (0.125)) < 0.0022
    )
    pattern = np.full((size, size, 3), (156, 211, 213), np.uint8)
    checker = ((np.floor(u * 8) + np.floor(v * 8)) % 2) == 0
    pattern[checker] = [174, 223, 220]
    pattern[lines] = [70, 133, 143]
    texture = directory / "pool-grid.png"
    Image.fromarray(pattern).save(texture)
    return env, hdr, texture


def build(directory, texture, baseline=False):
    mats = (
        Material("graphite", (0.025, 0.035, 0.048), 0.65, 0.29),
        Material("studio-floor", (0.012, 0.018, 0.024), 0.02, 0.83),
        Material("rim", (0.34, 0.37, 0.42), 0.97, 0.18),
        Material("gold-inlay", (0.55, 0.28, 0.07), 0.95, 0.22),
        TexturedMaterial(
            "pool-floor",
            (0.7, 0.7, 0.7),
            0.05,
            0.32,
            base_color_map=TextureMap(
                texture.as_uri(), hashlib.sha256(texture.read_bytes()).hexdigest()
            ),
        ),
    )
    meshes = []
    instances = []

    def add(mesh, material, node="set"):
        meshes.append(mesh)
        instances.append(Instance(len(instances) + 1, mesh.id, material, node))

    # A matte cyclorama prevents a visible panorama horizon in the product shot.
    profile = (
        [(-10.0, 0.063)]
        + [
            (2 + 1.5 * np.sin(a), 0.063 + 1.5 * (1 - np.cos(a)))
            for a in np.linspace(0, np.pi / 2, 33)
        ]
        + [(3.5, 8.0)]
    )
    vp = []
    vn = []
    vt = []
    for j, ((y0, z0), (y1, z1)) in enumerate(zip(profile[:-1], profile[1:])):
        normal = unit(np.array([0.0, -(z1 - z0), y1 - y0]))
        k = len(vp)
        vp.extend(((-10, y0, z0), (10, y0, z0), (10, y1, z1), (-10, y1, z1)))
        vn.extend([normal] * 4)
        vt.extend(((k, k + 1, k + 2), (k, k + 2, k + 3)))
    add(write_mesh(directory, "cyclorama", vp, vn, vt), "studio-floor", "floor")
    add(
        lathe(
            directory,
            "bowl",
            [
                (0.852, 0.01),
                (0.9, 0.01),
                (0.912, 0.035),
                (0.912, 0.184),
                (0.9, 0.20),
                (0.844, 0.20),
                (0.831, 0.185),
                (0.831, 0.035),
                (0.852, 0.01),
            ],
        ),
        "graphite",
    )
    add(
        lathe(
            directory,
            "rim-highlight",
            [(0.843, 0.196), (0.849, 0.205), (0.899, 0.205), (0.906, 0.196)],
        ),
        "rim",
    )
    add(
        lathe(
            directory, "gold-foot", [(0.878, 0.009), (0.887, 0.015), (0.894, 0.028), (0.888, 0.038)]
        ),
        "gold-inlay",
    )
    add(disk(directory, "pool-bottom", 0.84, FLOOR), "pool-floor")
    if baseline:
        mats = mats + (
            Material("opaque-water-baseline", (0.018, 0.18, 0.21), 0.0, 0.025),
            Material("opaque-bubble-baseline", (0.4, 0.5, 0.6), 1.0, 0.045),
        )
        add(disk(directory, "opaque-water", RADIUS, WATER), "opaque-water-baseline")
        p, n, tri = sphere(directory, "sphere")
        for j, (center, r) in enumerate(soap_bubbles(2.5)):
            add(
                write_mesh(directory, "opaque-sphere" + str(j), p * r + center, n, tri),
                "opaque-bubble-baseline",
            )
    return VisualScene(
        "water-native-baseline" if baseline else "water-native-base",
        tuple(meshes),
        mats,
        tuple(instances),
    )


def camera(key, t, size):
    angle = np.deg2rad(-92 + 23 * (t / 10))
    radius = 2.55 - 0.22 * np.sin(np.pi * t / 10)
    eye = (radius * np.cos(angle), radius * np.sin(angle), 1.55 + 0.12 * np.sin(t * 0.35))
    w, h = size
    f = 0.5 * h / np.tan(np.deg2rad(43 / 2))
    return Camera(
        "liquid-hero",
        key,
        look_at(eye, (0, 0, 0.40), (0, 0, 1)),
        w,
        h,
        f,
        f,
        w / 2,
        h / 2,
        0.02,
        30.0,
    )


def soap_bubbles(t):
    return [
        (
            np.array(
                [
                    -0.29 + 0.05 * np.sin(0.5 * t),
                    0.04 + 0.05 * np.cos(0.4 * t),
                    0.65 + 0.04 * np.sin(0.7 * t),
                ]
            ),
            0.20,
        ),
        (
            np.array([0.28 + 0.04 * np.cos(0.5 * t), 0.12, 0.91 + 0.055 * np.sin(0.4 * t + 0.6)]),
            0.145,
        ),
        (np.array([0.03 + 0.025 * np.sin(t), -0.28, 1.15 + 0.025 * np.sin(0.6 * t)]), 0.10),
        (np.array([0.41, -0.18, 0.41 + 0.03 * np.sin(0.8 * t)]), 0.072),
    ]


def remap_points(source, u, v, border):
    u = np.asarray(u, dtype="f4").ravel()
    v = np.asarray(v, dtype="f4").ravel()
    out = np.empty((len(u), 3), dtype=source.dtype)
    for start in range(0, len(u), 16384):
        stop = start + 16384
        out[start:stop] = cv2.remap(
            source, u[start:stop, None], v[start:stop, None], cv2.INTER_LINEAR, borderMode=border
        ).reshape(-1, 3)
    return out


def environment(directions, hdr):
    d = unit(directions)
    h, w = hdr.shape[:2]
    u = (np.arctan2(d[..., 1], d[..., 0]) / (2 * np.pi) + 0.5) * w - 0.5
    v = (0.5 - np.arcsin(np.clip(d[..., 2], -1, 1)) / np.pi) * h - 0.5
    return remap_points(hdr, u, v, cv2.BORDER_WRAP).reshape(*d.shape)


def sample_background(points, cam, background):
    R = pose_matrix(cam.world_pose)[:3, :3].astype("f4")
    eye = np.array(cam.world_pose.position_m, dtype="f4")
    q = (points - eye) @ R
    z = np.maximum(-q[:, 2], 1e-5)
    u = cam.fx_px * q[:, 0] / z + cam.cx_px - 0.5
    v = cam.cy_px - cam.fy_px * q[:, 1] / z - 0.5
    return remap_points(background, u, v, cv2.BORDER_REFLECT_101)


def floor_color(origins, directions, cam, bg):
    distance = (FLOOR - origins[:, 2]) / np.minimum(directions[:, 2], -1e-4)
    point = origins + directions * np.maximum(distance, 0)[:, None]
    return sample_background(point, cam, bg), np.maximum(distance, 0)


def water_pass(rgb, depth, cam, t, hdr):
    h, w = rgb.shape[:2]
    R = pose_matrix(cam.world_pose)[:3, :3].astype("f4")
    eye = np.array(cam.world_pose.position_m, dtype="f4")
    x = (np.arange(w, dtype="f4") + 0.5 - cam.cx_px) / cam.fx_px
    y = -(np.arange(h, dtype="f4") + 0.5 - cam.cy_px) / cam.fy_px
    xx, yy = np.meshgrid(x, y)
    local = unit(np.stack((xx, yy, -np.ones_like(xx)), -1))
    d = (local @ R.T).astype("f4")
    distance = (WATER - eye[2]) / np.minimum(d[:, :, 2], -1e-5)
    for _ in range(3):
        px = eye[0] + distance * d[:, :, 0]
        py = eye[1] + distance * d[:, :, 1]
        z, hx, hy = waves(px, py, t)
        denominator = d[:, :, 2] - hx * d[:, :, 0] - hy * d[:, :, 1]
        distance -= (eye[2] + distance * d[:, :, 2] - z) / np.minimum(denominator, -1e-5)
    px = eye[0] + distance * d[:, :, 0]
    py = eye[1] + distance * d[:, :, 1]
    radius = np.hypot(px, py)
    visible = (-local[:, :, 2] * distance) < depth + 0.002
    mask = (radius < RADIUS + 0.002) & (distance > 0) & visible
    p = eye + d[mask] * distance[mask, None]
    incoming = d[mask]
    _, hx, hy = waves(p[:, 0], p[:, 1], t)
    normal = unit(np.column_stack((-hx, -hy, np.ones_like(hx)))).astype("f4")
    direction, F, _ = refract(incoming, normal, 1.0, 1.333)
    bg = cv2.LUT(rgb, _LINEAR)
    base, path = floor_color(p, direction, cam, bg)
    # Air bubbles inside the water: analytic sphere entry/exit, one refraction pair.
    nearest = path.copy()
    for k in range(7):
        phase = (t * 0.35 + k * 0.143) % 1
        center = np.array(
            [0.22 * np.sin(k * 2.4), 0.22 * np.cos(k * 2.4), 0.045 + 0.085 * phase], dtype="f4"
        )
        r = 0.013 + 0.004 * (k % 3)
        oc = p - center
        b = np.sum(oc * direction, axis=1)
        disc = b * b - np.sum(oc * oc, axis=1) + r * r
        q = -b - np.sqrt(np.maximum(disc, 0))
        hit = (disc > 0) & (q > 1e-4) & (q < nearest)
        if not np.any(hit):
            continue
        idx = np.nonzero(hit)[0]
        a = p[hit] + direction[hit] * q[hit, None]
        n = unit(a - center)
        inside, front, tir = refract(direction[hit], n, 1.333, 1.0)
        exit_distance = np.maximum(0, -2 * np.sum((a - center) * inside, axis=1))
        exit_point = a + inside * exit_distance[:, None]
        exit_normal = -unit(exit_point - center)
        outgoing, back, _ = refract(inside, exit_normal, 1.0, 1.333)
        transmitted, _ = floor_color(exit_point, outgoing, cam, bg)
        reflection = environment(reflect(direction[hit], n), hdr) * 0.8
        total = front + (1 - front) * back
        color = transmitted * (1 - total[:, None]) + reflection * total[:, None]
        color[tir] = reflection[tir]
        base[idx] = color
        nearest[idx] = q[hit]
    transmission = np.exp(-path[:, None] * np.array([1.45, 0.28, 0.12], dtype="f4"))
    base = base * transmission + np.array([0.008, 0.07, 0.08], dtype="f4") * (1 - transmission)
    reflected = environment(reflect(incoming, normal), hdr) * 1.8
    color = base * (1 - F[:, None]) + reflected * F[:, None]
    coverage = np.clip(
        (RADIUS - radius[mask]) / (np.maximum(distance[mask], 0.1) / cam.fx_px) + 0.5, 0, 1
    )
    out = bg.copy()
    out[mask] = out[mask] * (1 - coverage[:, None]) + color * coverage[:, None]
    return out, d, local, dict(water_pixels=int(mask.sum()), underwater_bubbles=7)


def bubble_pass(image, directions, local, depth, cam, t, hdr):
    eye = np.array(cam.world_pose.position_m, dtype="f4")
    R = pose_matrix(cam.world_pose)[:3, :3].astype("f4")
    h, w = image.shape[:2]
    bubbles = sorted(soap_bubbles(t), key=lambda x: np.linalg.norm(x[0] - eye), reverse=True)
    pixels = 0
    for center, r in bubbles:
        q = (center - eye) @ R
        z = -q[2]
        cx = cam.fx_px * q[0] / z + cam.cx_px
        cy = cam.cy_px - cam.fy_px * q[1] / z
        pr = 1.35 * cam.fx_px * r / max(0.1, z - r)
        x0 = max(0, int(cx - pr))
        x1 = min(w, int(cx + pr) + 1)
        y0 = max(0, int(cy - pr))
        y1 = min(h, int(cy + pr) + 1)
        d = directions[y0:y1, x0:x1]
        local_directions = local[y0:y1, x0:x1]
        oc = eye - center
        b = np.sum(d * oc, axis=2)
        dist = np.sqrt(np.maximum(0, np.sum(oc * oc) - b * b))
        aa = z / cam.fx_px
        coverage = np.clip((r - dist) / aa + 0.5, 0, 1)
        disc = r * r - dist * dist
        hit = (coverage > 0) & (b < 0)
        entry = -b - np.sqrt(np.maximum(disc, 0))
        hit &= (-local_directions[:, :, 2] * entry) < depth[y0:y1, x0:x1]
        if not np.any(hit):
            continue
        v = d[hit]
        p = eye + entry[hit, None] * v
        n = unit(p - center)
        c = np.clip(-np.sum(v * n, axis=1), 0, 1)
        thickness = (
            360
            + 150 * (1 - n[:, 2])
            + 70 * np.sin(5 * n[:, 0] + 0.8 * t) * np.sin(7 * n[:, 1] - 0.6 * t)
        )
        front = thinfilm(c, thickness)
        exit_point = eye + (-b[hit] + np.sqrt(np.maximum(disc[hit], 0)))[:, None] * v
        backnormal = -unit(exit_point - center)
        cb = np.clip(-np.sum(v * backnormal, axis=1), 0, 1)
        back = thinfilm(cb, thickness * 0.93)
        rf = environment(reflect(v, n), hdr) * 1.5
        rb = environment(reflect(v, backnormal), hdr) * 0.7
        T = (1 - front) * (1 - back)
        region = image[y0:y1, x0:x1]
        before = region[hit].copy()
        shaded = before * T + rf * front + rb * (1 - front) * back
        alpha = coverage[hit, None]
        region[hit] = before * (1 - alpha) + shaded * alpha
        pixels += int(hit.sum())
    return image, pixels


def encode(image):
    image = np.maximum(image, 0)
    # A gentle highlight shoulder applies to added optical highlights only.
    high = image > 0.8
    image[high] = 0.8 + 0.2 * (1 - np.exp(-(image[high] - 0.8) / 0.2))
    np.clip(image, 0, 1, out=image)
    out = np.where(image <= 0.0031308, 12.92 * image, 1.055 * np.power(image, 1 / 2.4) - 0.055)
    return np.uint8(np.clip(out * 255 + 0.5, 0, 255))


def label(image, t, baseline=False):
    im = Image.fromarray(image)
    d = ImageDraw.Draw(im)
    w, h = im.size
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", max(12, int(h * 0.021)))
    font2 = ImageFont.truetype("C:/Windows/Fonts/bahnschrift.ttf", int(h * 0.046))
    d.text((w * 0.045, h * 0.047), "WATER / LIGHT", font=font2, fill=(230, 241, 243))
    text = "当前原生材质：不透明 PBR" if baseline else "实验预览：原生底景 + 水体光学合成"
    d.text((w * 0.046, h * 0.11), text, font=font, fill=(140, 205, 211))
    d.text(
        (w * 0.046, h * 0.93),
        "程序化波纹与泡泡运动 · 非流体动力学仿真",
        font=font,
        fill=(174, 190, 197),
    )
    if t > 9.5:
        im = Image.blend(im, Image.new("RGB", im.size), min(1, (t - 9.5) * 2))
    return im


def check_optics():
    d = np.array([[0, 0, -1]], dtype="f4")
    n = np.array([[0, 0, 1]], dtype="f4")
    v, F, tir = refract(d, n, 1.0, 1.333)
    assert np.max(abs(v - d)) < 1e-6 and not tir[0]
    assert abs(float(F[0]) - ((1 - 1.333) / (1 + 1.333)) ** 2) < 1e-6
    angle = np.deg2rad(40)
    d = np.array([[np.sin(angle), 0, -np.cos(angle)]], dtype="f4")
    v, _, _ = refract(d, n, 1.0, 1.333)
    assert abs(v[0, 0] * 1.333 - np.sin(angle)) < 1e-6
    d = np.array([[np.sin(np.deg2rad(60)), 0, -0.5]], dtype="f4")
    _, F, tir = refract(d, n, 1.333, 1.0)
    assert tir[0] and F[0] == 1
    assert np.max(thinfilm(np.array([0.2, 0.8], dtype="f4"), np.array([0, 0], dtype="f4"))) == 0
    return dict(
        normal_reflectance=round(((1 - 1.333) / (1 + 1.333)) ** 2, 8),
        normal_incidence=True,
        snell_40_degrees=True,
        total_internal_reflection_60_degrees=True,
        zero_thickness_film=True,
    )


def run(args):
    cv2.setNumThreads(2)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "cache"
    cache.mkdir(exist_ok=True)
    checks = check_optics()
    env, hdr, texture = resources(cache)
    scene = build(cache, texture)
    studio = StudioLighting(
        center_m=(0, 0, 0.15),
        scale_m=1.8,
        panel_strength=0.19,
        panel_size_scale=0.8,
        environment_map=RadianceEnvironment(
            env.as_uri(), hashlib.sha256(env.read_bytes()).hexdigest(), face_size=128
        ),
    )
    renderer = StudioRenderer(
        library_path=args.library,
        shader_directory=args.library.parent,
        device_index=args.device,
        studio=studio,
        exposure=2.4,
        panel_samples=64,
        profile="strict",
    )
    size = (args.width, args.height)
    indices = (0, 75, 150, 225, 285) if args.preview else range(300)
    path = output / "水与泡泡_实验预览_10秒.mp4"
    process = None
    records = []
    start = time.perf_counter()
    if not args.preview:
        process = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{size[0]}x{size[1]}",
                "-r",
                "30",
                "-i",
                "pipe:0",
                "-an",
                "-vf",
                "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
                "-c:v",
                "libx264",
                "-crf",
                "15",
                "-preset",
                "medium",
                "-threads",
                "2",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "iec61966-2-1",
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )
    try:
        with closing(renderer.open_scene(scene)) as session:
            for i in indices:
                t = i / FPS
                key = FrameKey(scene.key, "optics-study", 0, i, i, "authored")
                frame = SceneFrame(
                    key, t, (NodePose("set", Pose()), NodePose("floor", Pose((0, 0, -0.055))))
                )
                cam = camera(key, t, size)
                tick = time.perf_counter()
                capture = session.capture(
                    frame,
                    CaptureRequest(cam, RenderPath.RASTER, (Channel.RGB, Channel.FORWARD_DEPTH)),
                )
                planes = {p.channel: p.data for p in capture.planes}
                rgb = np.frombuffer(planes[Channel.RGB], np.uint8).reshape(
                    args.height, args.width, 3
                )
                depth = np.frombuffer(planes[Channel.FORWARD_DEPTH], "<f4").reshape(
                    args.height, args.width
                )
                image, d, local, info = water_pass(rgb, depth, cam, t, hdr)
                image, pixels = bubble_pass(image, d, local, depth, cam, t, hdr)
                image = label(encode(image), t)
                if process:
                    process.stdin.write(image.tobytes())
                if args.preview or i % 60 == 0 or i == 299:
                    image.save(output / f"frame-{i:03d}.png")
                    records.append(
                        dict(
                            frame=i,
                            time_s=t,
                            seconds=time.perf_counter() - tick,
                            bubble_pixels=pixels,
                            **info,
                        )
                    )
                    print(json.dumps(records[-1]), flush=True)
                del image, d, local, capture, rgb, depth
            diagnostics = session.diagnostics()
    finally:
        if process:
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError("FFmpeg encode failed")
    if args.preview:
        baseline = build(cache, texture, baseline=True)
        key = FrameKey(baseline.key, "baseline", 0, 75, 75, "authored")
        frame = SceneFrame(
            key, 2.5, (NodePose("set", Pose()), NodePose("floor", Pose((0, 0, -0.055))))
        )
        cam = camera(key, 2.5, size)
        with closing(renderer.open_scene(baseline)) as session:
            capture = session.capture(frame, CaptureRequest(cam, RenderPath.RASTER, (Channel.RGB,)))
            native = np.frombuffer(capture.planes[0].data, np.uint8).reshape(
                args.height, args.width, 3
            )
            label(native, 2.5, True).save(output / "native-opaque-baseline.png")
    report = dict(
        kind="experimental-display-linear-optical-compositor",
        native_public_material="opaque metallic-roughness only",
        native_diagnostics=diagnostics,
        optics_checks=checks,
        records=records,
        output_size=size,
        fps=30,
        frames=len(indices),
        elapsed_s=time.perf_counter() - start,
        features=[
            "native opaque set and camera/depth",
            "procedural heightfield normals",
            "Snell direction and exact unpolarized Fresnel",
            "one air-sphere entry/exit pair below water",
            "three-wavelength thin-film bubble tint",
        ],
        limitations=[
            "not native transmission Material or render pass ABI",
            "display-linear compositing over tone-mapped native pixels, not scene-linear transport",
            "single visible background lookup, no recursive transparency",
            "no physical caustics, dispersion, foam or validated fluid dynamics",
            "opaque native depth/instance labels do not include composed transparent surfaces",
        ],
    )
    if not args.preview:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"],
            check=True,
        )
        probe = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-count_frames",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height,nb_read_frames,r_frame_rate,duration:format=duration,size",
                    "-of",
                    "json",
                    str(path),
                ]
            )
        )
        assert (
            int(probe["streams"][0]["nb_read_frames"]) == 300
            and abs(float(probe["format"]["duration"]) - 10) < 0.01
        )
        report["video"] = probe
    (output / ("preview.json" if args.preview else "film.json")).write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print("Completed", output, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--device", type=int, default=1)
    p.add_argument("--width", type=int, default=1440)
    p.add_argument("--height", type=int, default=810)
    p.add_argument("--preview", action="store_true")
    run(p.parse_args())
