"""Film the recorded held-out screw trajectory at real time. No physics stepping or policy calls.

python examples/panda_multiturn_film.py --scene original.xml --trace cpu03-closed.npz --summary cpu03-summary.json \
    --eval-source --rollout eval02/heldout_trace.npz --backend-label "Native MuJoCo CPU" --out multiturn.mp4

Requires the project's MuJoCo, NumPy and Pillow plus an FFmpeg encoder with libx264.
Linux headless example: MUJOCO_GL=egl python examples/panda_multiturn_film.py ...
Use --diagram-only for two measured orthographic views without an OpenGL context.
"""
import argparse
from contextlib import ExitStack
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from _panda_grasp_insert_scene import PAD_NAMES
from _panda_multiturn_metrics import _relative_turns
from _panda_multiturn_scene import ANGLE, DEPTH, build_multiturn_scene


WIDTH, HEIGHT = 1280, 720
MAIN, DETAIL = (714, 406), (522, 406)
BG, PANEL, INK, MUTED = "#101a21", "#192831", "#edf2ed", "#abc2ca"
LEFT, RIGHT, MARK = "#5ec5eb", "#f38282", "#ffd36a"
CORNERS = np.array(list(itertools.product((-1., 1.), repeat=3)))


def load(args):
    known = (args.rollout.with_name("heldout.json"), args.rollout.with_suffix(".json"), args.rollout.with_name("report.json"))
    receipt = args.receipt or next((p for p in known if p.is_file()), None)
    evidence = json.loads(receipt.read_text(encoding="utf8")) if receipt else {}
    device = evidence.get("schema") == "panda-multiturn-musa-v1"
    if device:
        if evidence["mode"] != "frozen_policy" or not evidence["policy_sha256"]:
            raise ValueError("the recorded device run did not execute a frozen policy")
        if hashlib.sha256(args.rollout.read_bytes()).hexdigest() != evidence["trace_sha256"]:
            raise ValueError("device trace differs from its recorded digest")
    provenance = evidence.get("source" if device else "scene", {})
    scene = build_multiturn_scene(args.scene, args.trace, args.summary, source_tick=provenance.get("source_tick"),
                                  training_source=not (args.eval_source or evidence.get("source_role")=="evaluation"))
    if device and scene.xml_sha256 != evidence["scene_sha256"]:
        raise ValueError("reconstructed scene differs from the device receipt")
    for key in ("source_scene_sha256", "trace_sha256", "source_tick"):
        if provenance and scene.provenance[key] != provenance[key]:
            raise ValueError(f"multi-turn scene differs from the held-out receipt at {key}")
    m = mj.MjModel.from_xml_string(scene.xml)
    shapes = dict(qpos=(m.nq,), jaw_m=(2,), wrist_rad=(), pad_normal_n=(2,), angle_rad=(), slide_m=(),
                  part_rot=(3, 3), part_xyz=(3,), board_rot=(3, 3), board_xyz=(3,),
                  right_hand_rot=(3, 3), right_hand_xyz=(3,))
    with np.load(args.rollout, allow_pickle=False) as archive:
        t = np.asarray(archive["time_s"], float)
        if (t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all()
                or not np.allclose(np.diff(t), scene.timestep, rtol=.002, atol=1e-9)):
            raise ValueError("expected consecutive physics inputs from the held-out replay")
        a = {"time_s": t}
        for name, shape in shapes.items():
            x = np.asarray(archive[name], float)
            if x.shape != (len(t), *shape) or not np.isfinite(x).all():
                raise ValueError(f"invalid recorded {name}")
            a[name] = x
    if (a["pad_normal_n"] < 0.).any():
        raise ValueError("negative normal load")
    for key, columns in (("jaw_m", list(scene.motor_qadr[14:])), ("wrist_rad", scene.motor_qadr[13]),
                         ("angle_rad", int(m.joint(ANGLE).qposadr[0])), ("slide_m", int(m.joint(DEPTH).qposadr[0]))):
        if not np.allclose(a["qpos"][:, columns], a[key], atol=1e-8, rtol=0):
            raise ValueError(f"recorded {key} disagrees with the reconstructed joint layout")
    turns, travel = _relative_turns(a)
    if (not np.allclose(2*np.pi*turns, a["angle_rad"]-a["angle_rad"][0], atol=1e-4, rtol=0)
            or not np.allclose(travel, a["slide_m"]-a["slide_m"][0], atol=1e-6, rtol=0)):
        raise ValueError("joint and measured board-relative workpiece motions disagree")
    a.update(turns=turns, travel=travel)
    physics = str(evidence["device"])+" / MUSA" if device else evidence.get("physics", "")
    backend = args.backend_label or ("Native MuJoCo CPU" if physics == "native-cpu" else physics)
    return m, a, backend


class Closeup:
    def __init__(self, model, trace):
        self.m, self.d, self.a = model, mj.MjData(model), trace
        self.sites = {name: model.site(site).id for name, site in
                      (("part", "screw_axis"), ("board", "assembly_entry"), ("right_hand", "right_grasp_center"))}
        self.boxes = [model.geom(n).id for n in ("part_handle", *PAD_NAMES)]
        self.walls = [model.geom(f"board_wall_{i}").id for i in range(4)]
        if any(model.geom_type[g] != mj.mjtGeom.mjGEOM_BOX for g in self.boxes):
            raise ValueError("expected recorded handle and both rectangular finger pads")
        # Display colors distinguish the original collision geometry in both views.
        for g, rgba in zip(self.boxes, ((.64,.62,.54,1.), (.24,.70,.90,1.), (.93,.43,.43,1.)), strict=True):
            model.geom_rgba[g] = rgba
        self.options = mj.MjvOption()
        self.options.sitegroup[:] = 0
        self.camera = mj.MjvCamera()
        self.camera.type = mj.mjtCamera.mjCAMERA_FREE
        self.camera.distance = .137
        self.angle = (135., 22.)

    def frame(self, k):
        d, m = self.d, self.m
        d.qpos[:] = self.a["qpos"][k]
        d.time = self.a["time_s"][k]
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_camlight(m, d)
        for name, site in self.sites.items():
            if (not np.allclose(d.site_xpos[site], self.a[name+"_xyz"][k], atol=2e-6, rtol=0.)
                    or not np.allclose(d.site_xmat[site].reshape(3, 3), self.a[name+"_rot"][k], atol=5e-6, rtol=0.)):
                raise ValueError(f"scene FK differs from recorded {name} pose at input {k}")

    def marker(self):
        # A visualization-only painted bar on the handle's outer face, fixed in its material axes.
        g = self.boxes[0]
        r = self.d.geom_xmat[g].reshape(3, 3)
        ax = self.d.site_xmat[self.sites["board"]].reshape(3, 3)[:, 2]
        hx, _, hz = self.m.geom_size[g]
        face = -1. if r[:, 2] @ ax >= 0 else 1.
        origin = self.d.geom_xpos[g] + face*(hz+.00025)*r[:, 2]
        return origin, origin+.85*hx*r[:, 0], r

    def native_view(self, renderer):
        azimuth, elevation = self.angle
        self.camera.azimuth, self.camera.elevation = (azimuth+180.) % 360., -elevation
        self.camera.lookat[:] = self.d.geom_xpos[self.boxes].mean(0)
        renderer.update_scene(self.d, camera=self.camera, scene_option=self.options)

    def scout(self, renderer, indices):
        # Use one fixed world orientation chosen for visibility across closed and open states.
        ids = self.boxes
        scores = {}
        renderer.enable_segmentation_rendering()
        try:
            for k in indices:
                self.frame(int(k))
                for az in (0., 60., 120., 180., 240., 300.):
                    for el in (12., 37.):
                        self.angle = (az, el)
                        self.native_view(renderer)
                        seg = renderer.render()
                        geom = np.where(seg[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM), seg[:, :, 0], -1)
                        areas = [np.count_nonzero(geom == g) for g in ids]
                        score = np.log1p(areas[0]) + np.log1p(min(areas[1:])) + .25*np.log1p(max(areas[1:]))
                        scores.setdefault(self.angle, []).append(score)
        finally:
            renderer.disable_segmentation_rendering()
        self.angle = max(scores, key=lambda a: (min(scores[a]), sum(scores[a])))

    def render(self, renderer):
        self.native_view(renderer)
        start, end, rotation = self.marker()
        scn = renderer.scene
        if scn.ngeom >= scn.maxgeom:
            raise RuntimeError("render scene has no room for the visual fiducial")
        marker = scn.geoms[scn.ngeom]
        mj.mjv_initGeom(marker, mj.mjtGeom.mjGEOM_BOX, np.array([np.linalg.norm(end-start)*.5, .0011, .00025]),
                        (start+end)*.5, rotation.ravel(), np.array([1., .76, .12, 1.], dtype=np.float32))
        marker.emission = .6
        scn.ngeom += 1
        return Image.fromarray(renderer.render()).convert("RGB")

    def projection(self, size, side=False):
        # Orthographic projection of actual box corners in board axes, with no occlusion.
        image = Image.new("RGB", size, PANEL)
        draw = ImageDraw.Draw(image)
        center = self.d.site_xpos[self.sites["part"]]
        board = self.d.site_xmat[self.sites["board"]].reshape(3, 3)
        bx, by = board[:, 0], board[:, 2 if side else 1]
        pixels_per_m = min(size[0]/.12, size[1]/.105)
        def project(points):
            rel = np.asarray(points)-center
            xy = np.stack((rel@bx, -rel@by), axis=-1)*pixels_per_m + np.asarray(size)*.5
            return [tuple(v) for v in xy]
        x, y = np.asarray(size)//2
        draw.line((18, y, size[0]-18, y), fill="#304650")
        draw.line((x, 34, x, size[1]-22), fill="#304650")
        for g in self.walls:
            corners = self.d.geom_xpos[g]+(CORNERS*self.m.geom_size[g])@self.d.geom_xmat[g].reshape(3,3).T
            draw.polygon(_hull(project(corners)), fill="#263941", outline="#344b55")
        for g, fill, edge in zip(self.boxes, ("#62665e", "#25566a", "#70474c"), ("#d9decf", LEFT, RIGHT), strict=True):
            corners = self.d.geom_xpos[g]+(CORNERS*self.m.geom_size[g])@self.d.geom_xmat[g].reshape(3,3).T
            draw.polygon(_hull(project(corners)), fill=fill, outline=edge, width=3)
        a, b, _ = self.marker()
        p, q = project((a,b))
        draw.line((p,q), fill=MARK, width=6)
        draw.ellipse((q[0]-4,q[1]-4,q[0]+4,q[1]+4), fill=MARK)
        return image


def _hull(points):
    points = sorted(set(points))
    def chain(seq):
        keep = []
        for p in seq:
            while len(keep) >= 2:
                a, b = keep[-2:]
                if (b[0]-a[0])*(p[1]-a[1]) > (b[1]-a[1])*(p[0]-a[0]):
                    break
                keep.pop()
            keep.append(p)
        return keep
    return chain(points)[:-1]+chain(reversed(points))[:-1]


def fonts(path):
    if path is None:
        candidates = (Path("C:/Windows/Fonts/msyh.ttc"), Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
                      Path("/System/Library/Fonts/PingFang.ttc"))
        path = next((p for p in candidates if p.is_file()), None)
    def face(size):
        if path:
            return ImageFont.truetype(str(path),size)
        try:
            return ImageFont.truetype("DejaVuSans.ttf",size)
        except OSError:
            return ImageFont.load_default(size=size)
    return bool(path), [face(size) for size in (30, 23, 17, 14)]


class Layout:
    def __init__(self, a, font_path, diagram, backend):
        self.a, self.diagram = a, diagram
        self.zh, (self.title, self.number, self.label, self.small) = fonts(font_path)
        txt = self.text
        self.background = Image.new("RGB", (WIDTH, HEIGHT), BG)
        d = ImageDraw.Draw(self.background)
        d.text((18, 9), txt("双指旋入", "Two-finger screw turning"), fill=INK, font=self.title)
        subtitle = txt("冻结策略 · 实测轨迹回放 · 实时速度", "Frozen policy  /  measured trajectory  /  real time")
        d.text((20, 49), subtitle + ("   /   "+backend if backend else ""), fill=MUTED, font=self.label)
        self.tiles = [
            (txt("工件净转  /  圈", "Net screw turns  /  rev"), a["turns"][:,None], (MARK,)),
            (txt("末端腕关节  /  度", "Wrist joint 7  /  deg"), np.rad2deg(a["wrist_rad"])[:,None], ("#aadaa5",)),
            (txt("实测单指开度  /  mm", "Finger opening  /  mm each"), 1000.*a["jaw_m"], (LEFT,RIGHT)),
            (txt("垫对工件的法向力  /  N", "Pad normal force  /  N"), a["pad_normal_n"], (LEFT,RIGHT))]
        self.graphs = []
        self.t0, self.t1 = a["time_s"][[0,-1]]
        for i, (name, values, colors) in enumerate(self.tiles):
            x = 16+314*i
            d.rounded_rectangle((x,501,x+304,696), radius=9, fill=PANEL)
            d.text((x+12,511), name, fill=MUTED, font=self.label)
            rect = (x+12,585,x+292,667)
            self.graphs.append(rect)
            x0,y0,x1,y1 = rect
            d.line((x0,y1,x1,y1), fill="#4d626a")
            low = min(0., float(values.min()))
            high = max(low+.01, float(values.max()))
            times = a["time_s"]
            px = x0+(times-self.t0)/(self.t1-self.t0)*(x1-x0)
            for j, color in enumerate(colors):
                py = y1-(values[:,j]-low)/(high-low)*(y1-y0)
                d.line(list(zip(px.tolist(), py.tolist())), fill=color, width=2)
            d.text((x0,672), "0 s", fill=MUTED, font=self.small)
            d.text((x1,672), f"{self.t1-self.t0:g} s", fill=MUTED, font=self.small, anchor="ra")

    def text(self, zh, en):
        return zh if self.zh else en

    def frame(self, rig, renderer, k):
        page = self.background.copy()
        main = rig.projection(MAIN, side=True) if self.diagram else rig.render(renderer)
        page.paste(main,(16,82))
        page.paste(rig.projection(DETAIL),(742,82))
        d, txt = ImageDraw.Draw(page), self.text
        heading = txt("孔板侧面投影","Board-frame side projection") if self.diagram else txt("双指近景","Finger close-up")
        for x, label in ((16, heading), (742, txt("孔板正视投影","Board-frame plan view"))):
            box = d.textbbox((x+10,90), label, font=self.label)
            d.rounded_rectangle((x+3,85,box[2]+8,box[3]+5), radius=4, fill="#152229")
            d.text((x+10,90), label, fill=INK, font=self.label)
        t = self.a["time_s"][k]-self.t0
        d.text((1263, 13), f"{t:05.2f} s   /   {self.t1-self.t0:g} s", font=self.number, fill=INK, anchor="ra")
        feed = 1000.*self.a["travel"][k]
        d.text((1263,48), txt(f"实测进给  {feed:+.2f} mm", f"Measured advance  {feed:+.2f} mm"),
               font=self.label, fill=MUTED, anchor="ra")
        # A virtual painted mark clarifies rotation without changing the recorded geometry or contact.
        d.text((751,460), txt("黄线  工件固连标记", "Gold  /  mark fixed to screw"), font=self.small, fill=MARK,
               stroke_width=2, stroke_fill=PANEL)
        for i, ((_, values, colors), rect) in enumerate(zip(self.tiles,self.graphs,strict=True)):
            x0,y0,x1,y1 = rect
            if len(colors)==1:
                precision = 2 if i==0 else 1
                d.text((x0,543), f"{values[k,0]:+.{precision}f}", fill=colors[0], font=self.number)
            else:
                for j, color in enumerate(colors):
                    side = txt(("左","右")[j],("L","R")[j])
                    d.text((x0+132*j,543), f"{side} {values[k,j]:.1f}", fill=color, font=self.number)
            cursor = x0+t/(self.t1-self.t0)*(x1-x0)
            d.line((cursor,y0,cursor,y1),fill=INK,width=1)
        return page


def ffmpeg(binary):
    if binary:
        return str(binary)
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError("FFmpeg with libx264 is required; supply --ffmpeg or place ffmpeg on PATH") from exc


def run(args):
    if not 1 <= args.fps <= 120 or args.out.suffix.lower() != ".mp4":
        raise ValueError("expected an MP4 destination and a positive frame rate up to 120 fps")
    if args.out.exists():
        raise FileExistsError(args.out)
    encoder = ffmpeg(args.ffmpeg)
    model, a, backend = load(args)
    rig = Closeup(model, a)
    layout = Layout(a,args.font,args.diagram_only,backend)
    ts = a["time_s"]
    duration = ts[-1]-ts[0]
    frames = round(duration*args.fps)
    if frames < 1:
        raise ValueError("trajectory is shorter than one video frame")
    # Frame i covers [i/fps,(i+1)/fps), exposing the nearest actual physics input.
    clock = ts[0] + np.arange(frames)/args.fps
    hi = np.clip(np.searchsorted(ts, clock), 1, len(ts)-1)
    selected = np.where(clock-ts[hi-1] <= ts[hi]-clock, hi-1, hi)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        renderer = None
        if not args.diagram_only:
            model.vis.global_.offwidth = max(model.vis.global_.offwidth, MAIN[0])
            model.vis.global_.offheight = max(model.vis.global_.offheight, MAIN[1])
            model.vis.global_.fovy = 38.
            renderer = stack.enter_context(mj.Renderer(model, height=MAIN[1], width=MAIN[0]))
            rig.scout(renderer, np.unique([0, len(ts)//2, a["jaw_m"].mean(1).argmax()]))
        tempdir = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=args.out.parent)))
        temp = tempdir/"film.mp4"
        cmd = [encoder, "-v", "error", "-nostdin", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{WIDTH}x{HEIGHT}", "-r", str(args.fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            try:
                for k in selected:
                    rig.frame(int(k))
                    proc.stdin.write(layout.frame(rig,renderer,int(k)).tobytes())
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError("FFmpeg could not encode the measured replay")
        if args.out.exists():
            raise FileExistsError(args.out)
        temp.replace(args.out)
    print(f"{args.out}  {frames} frames at {args.fps} fps ({frames/args.fps:.3f} s)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "trace", "summary", "rollout", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--font", type=Path, help="Chinese TTF/TTC font; default detects system CJK fonts, else English.")
    p.add_argument("--ffmpeg", type=Path, help="FFmpeg executable; otherwise PATH or installed imageio-ffmpeg.")
    p.add_argument("--eval-source", action="store_true", help="Rebuild the independent CPU03 source scene used by eval02.")
    p.add_argument("--receipt", type=Path, help="Optional evaluation receipt; defaults to heldout.json beside the rollout.")
    p.add_argument("--backend-label", help="Recorded physics backend for the caption; defaults to the evaluation receipt.")
    p.add_argument("--diagram-only", action="store_true", help="Show measured side and plan views without OpenGL.")
    run(p.parse_args())
