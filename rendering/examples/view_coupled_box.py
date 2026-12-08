"""Live RGB/depth/ID views of the Phymeo HOST two-slider and free-box example."""
from dataclasses import replace
from math import pi, sin
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
import webbrowser

from phymeo.sim import CoupledRobotSolver
from phymeo.sim.coupled_host import build_example_model
from phymeo_rendering import LiveSceneViewer, StudioRenderer
from phymeo_rendering.assets import Material
from phymeo_rendering.cameras import Camera
from phymeo_rendering.photography import studio_lighting
from phymeo_rendering.scene import Instance, VisualScene
from phymeo_rendering.sim_frame import scene_frame_from_sim

from _panda_scene import box, look_at, write_mesh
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


def camera(name, eye, up):
    pose = look_at(eye, (0., 0., .25), up)
    return lambda frame: Camera(name, frame.key, pose, 960, 540, 900., 900., 480., 270., .01, 5.)


def run(args):
    if args.steps is not None and args.steps < 0:
        raise ValueError("--steps must be nonnegative")
    model, arms, body = build_example_model(kp=100., kd=12.)
    links = {handle.name: model.lookup(handle, "link", "tool") for handle in arms}
    links["box"] = model.lookup(body, "link", "body")
    views = {"overview": camera("overview", (.27, -.67, .57), (0., 0., 1.)),
             "overhead": camera("overhead", (0., 0., 1.), (0., 1., 0.))}
    lights = replace(studio_lighting(), center_m=(0., 0., .25), scale_m=.4)

    def renderer():
        return StudioRenderer(library_path=args.library, shader_directory=args.library.parent,
                              device_index=args.device_index, studio=lights, panel_samples=16)

    dt, publish_every = .004, 5
    with TemporaryDirectory(prefix="phymeo-coupled-view-") as directory:
        scene = visual_scene(Path(directory))
        with CoupledRobotSolver(model) as solver, LiveSceneViewer(
            scene, cameras=views, renderer_factory=renderer, title="双滑台与自由箱体",
            fps=15, port=args.port, camera_labels={"overview": "全景", "overhead": "俯视"},
        ) as viewer:
            state, out, control = model.state(), model.state(), model.control()

            def publish():
                frame = solver.observe().frame
                viewer.publish(scene_frame_from_sim(scene, model, frame, links))

            publish()
            print(f"{viewer.url}  scene=coupled-box  physics={dt}s/step  Ctrl+C to stop", flush=True)
            if not args.no_browser:
                webbrowser.open(viewer.url)
            start, tick = perf_counter(), 0
            try:
                while args.steps is None or tick < args.steps:
                    target = .035 * sin(2 * pi * .5 * tick * dt)
                    for handle, squeeze in zip(arms, (1., -1.)):
                        control.set_joint_targets(handle, q=[target], feedforward=[squeeze])
                    receipt = solver.step(state, out, control, dt)
                    if receipt.accepted != (True,):
                        raise RuntimeError(f"coupled step rejected: {receipt.reason}")
                    state, out = out, state
                    tick += 1
                    if tick % publish_every == 0 or tick == args.steps:
                        publish()
                        sleep(max(0., start + tick * dt - perf_counter()))
            except KeyboardInterrupt:
                pass
            print(f"Complete: {tick} physics steps, simulation time {state.time[0]:.3f} s", flush=True)
