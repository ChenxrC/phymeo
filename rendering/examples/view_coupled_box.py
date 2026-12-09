"""Browser and desktop views of the Phymeo HOST two-slider and free-box example."""
from contextlib import ExitStack, closing, contextmanager
from dataclasses import replace
from math import pi, sin
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from types import SimpleNamespace
import webbrowser

from phymeo.sim import CoupledRobotSolver
from phymeo.sim.coupled_host import build_example_model
from phymeo_rendering import LiveSceneViewer, StudioRenderer
from phymeo_rendering.assets import Material
from phymeo_rendering.photography import studio_lighting
from phymeo_rendering.scene import Instance, VisualScene
from phymeo_rendering.sim_frame import scene_frame_from_sim

from _desktop_orbit import DesktopOrbit
from _panda_scene import box, write_mesh
from material_orbit import sphere_mesh


def visual_scene(directory):
    tip = write_mesh(directory, "tip", *sphere_mesh(.0625, 32, 64))
    block = box(directory, "cube", (.125, .125, .125))
    materials = (Material("blue", (.04, .22, .55), .2, .32),
                 Material("orange", (.80, .24, .05), .2, .32),
                 Material("ivory", (.75, .70, .55), .1, .42))
    instances = (Instance(1, tip.id, "blue", "left"), Instance(2, tip.id, "orange", "right"),
                 Instance(3, block.id, "ivory", "box"))
    return VisualScene("coupled-box", (tip, block), materials, instances)


def camera(name):
    orbit = DesktopOrbit.from_preset(name)
    return lambda frame: orbit.camera(name, frame.key)


STEP_MS = 4
CAMERA_LABELS = {"overview": "全景", "overhead": "俯视"}
NODE_LABELS = {"left": "左滑台", "right": "右滑台", "box": "自由箱体"}


class BoxMotion:
    def __init__(self, model, solver, arms, links):
        self.solver, self.model, self.arms, self.links = solver, model, arms, links
        self.state, self.out, self.control = model.state(), model.state(), model.control()
        self.tick = 0

    def advance_to(self, tick):
        dt = STEP_MS / 1000
        while self.tick < tick:
            target = .035 * sin(2 * pi * .5 * self.tick * dt)
            for handle, squeeze in zip(self.arms, (1., -1.)):
                self.control.set_joint_targets(handle, q=[target], feedforward=[squeeze])
            receipt = self.solver.step(self.state, self.out, self.control, dt)
            if receipt.accepted != (True,):
                raise RuntimeError(f"coupled step rejected: {receipt.reason}")
            self.state, self.out = self.out, self.state
            self.tick += 1

    def snapshot(self, scene):
        return scene_frame_from_sim(scene, self.model, self.solver.observe().frame, self.links)


@contextmanager
def open_scene(args):
    model, arms, body = build_example_model(kp=100., kd=12.)
    links = {handle.name: model.lookup(handle, "link", "tool") for handle in arms}
    links["box"] = model.lookup(body, "link", "body")
    views = {name: camera(name) for name in CAMERA_LABELS}
    lights = replace(studio_lighting(), center_m=(0., 0., .25), scale_m=.4)

    def renderer():
        return StudioRenderer(library_path=args.library, shader_directory=args.library.parent,
                              device_index=args.device_index, studio=lights, panel_samples=16)

    with TemporaryDirectory(prefix="phymeo-coupled-view-") as directory:
        scene = visual_scene(Path(directory))
        with CoupledRobotSolver(model) as solver:
            yield scene, views, renderer, BoxMotion(model, solver, arms, links)


class DesktopBoxView:
    """The desktop worker owns both solver and renderer. Its timeline uses milliseconds."""

    def __init__(self, args):
        with ExitStack() as stack:
            self.scene, self.views, renderer, self.motion = stack.enter_context(open_scene(args))
            self.scene_entries = tuple((NODE_LABELS.get(node, node), node)
                                       for node in dict.fromkeys(i.node_id for i in self.scene.instances))
            self.session = stack.enter_context(closing(renderer().open_scene(self.scene)))
            self.last_tick = None if args.steps is None else args.steps * STEP_MS
            self._frame = None
            self.resources = stack.pop_all()

    @property
    def physics_tick(self):
        return self.motion.tick * STEP_MS

    def capture_view(self, index, tick, *, pose=None):
        import numpy as np
        from phymeo_rendering.outputs import Channel
        from phymeo_rendering.pipeline import CaptureRequest, RenderPath

        started = perf_counter()
        self.motion.advance_to(tick // STEP_MS)
        stepped = perf_counter()
        if self._frame is None or self._frame.key.tick != self.motion.tick:
            self._frame = self.motion.snapshot(self.scene)
        frame = self._frame
        selected = self.views[tuple(CAMERA_LABELS)[index]](frame)
        if pose is not None:
            selected = replace(selected, world_pose=pose)
        prepared = perf_counter()
        shot = self.session.capture(frame, CaptureRequest(selected, RenderPath.RASTER, (Channel.RGB,)))
        self.stage_ms = {"physics_ms": 1000*(stepped-started),
                         "frame_prep_ms": 1000*(prepared-stepped),
                         "capture_ms": 1000*(perf_counter()-prepared)}
        if (shot.frame_key, shot.camera, shot.time_s) != (frame.key, selected, frame.time_s):
            raise RuntimeError("desktop capture differs from the confirmed simulation frame")
        return np.frombuffer(shot.planes[0].data, np.uint8).reshape(selected.height, selected.width, 3)

    def close(self):
        self.resources.close()


def run(args):
    if args.steps is not None and args.steps < 0:
        raise ValueError("--steps must be nonnegative")
    if getattr(args, "window", False):
        from view_eight_studio import show_window
        fps = getattr(args, "window_fps", None) or 30
        settings = SimpleNamespace(wide_size=(960, 540), focal_px=900., fps=fps,
                                   motion=None, smoke_frames=None)
        return show_window(settings, view_factory=lambda _: DesktopBoxView(args),
                           view_names=tuple(CAMERA_LABELS.values()), title="Phymeo · 双滑台与自由箱体",
                           close_at_end=args.steps is not None,
                           orbit_cameras=tuple(DesktopOrbit.from_preset(name) for name in CAMERA_LABELS))
    with open_scene(args) as (scene, views, renderer, motion):
        with LiveSceneViewer(scene, cameras=views, renderer_factory=renderer, title="双滑台与自由箱体",
                             fps=15, port=args.port, camera_labels=CAMERA_LABELS) as viewer:
            viewer.publish(motion.snapshot(scene))
            print(f"{viewer.url}  scene=coupled-box  physics={STEP_MS/1000:g}s/step  Ctrl+C to stop", flush=True)
            if not args.no_browser:
                webbrowser.open(viewer.url)
            start = perf_counter()
            try:
                while args.steps is None or motion.tick < args.steps:
                    next_tick = motion.tick + 5
                    motion.advance_to(next_tick if args.steps is None else min(next_tick, args.steps))
                    viewer.publish(motion.snapshot(scene))
                    sleep(max(0., start + motion.tick * STEP_MS / 1000 - perf_counter()))
            except KeyboardInterrupt:
                pass
            print(f"Complete: {motion.tick} physics steps, simulation time {motion.state.time[0]:.3f} s", flush=True)
