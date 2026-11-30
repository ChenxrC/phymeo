"""Opt-in native helper and whole-sample recovery regressions.

PHYMEO_NATIVE_CANDIDATE_DLL selects the assigned GPU bundle; no implicit GPU.
Optional PHYMEO_NATIVE_OPAQUE_BOUNDS_SOURCE pins frozen shader sources and
PHYMEO_NATIVE_CANDIDATE_GLSLANG selects the official compiler. The missing-exit
test deliberately drops a secondary hardware candidate ONLY in its test shader;
production precise traversal and all material/scene inputs remain unchanged.
"""

import hashlib
import importlib.util
import json
import math
import os
import shutil
import struct
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import phymeo_rendering
from phymeo_rendering.assets import DielectricMaterial, Material
from phymeo_rendering.backends.native import NativeBackend, _rotation
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest, RenderPath
from phymeo_rendering.scene import Instance, Pose, VisualScene
from phymeo_rendering.studio import StudioLighting
from test_dielectric_opaque_bounds import exact_possible, exact_world_box

RENDERING = Path(phymeo_rendering.__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "opaque_bounds_fixture", RENDERING / "examples/_dielectric_scene.py"
)
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def replace_camera_probe_main(source, main):
    # Replace only the named camera entrypoint, retaining all production helpers.
    import re

    anchor = "#ifdef PR_DIELECTRIC_CAMERA_PASS\n"
    if source.count(anchor) != 1:
        raise ValueError("one production camera branch required")
    start = source.index(anchor) + len(anchor)
    tail = re.search(r"(?m)^#else[ \t]*\nvoid main[ \t]*\(", source[start:])
    if tail is None:
        raise ValueError("camera/raster delimiter missing")
    end = start + tail.start()
    if len(re.findall(r"\bvoid\s+main\s*\(", source[start:end])) != 1:
        raise ValueError("ambiguous production camera main")
    if "residentDielectricCameraRadiance" not in main:
        raise ValueError("retain production camera helpers for native ABI")
    return source[:start] + main + "\n" + source[end:]


def compile_variant(root, bundle, sources, compiler, *, helper_probe=False, omit_secondary_exit=False):
    root.mkdir()
    local = root / "source"
    shutil.copytree(sources, local)
    assert "dielectricOpaqueStackPossible" in (local / "resident_dielectric_transport.glsl").read_text(
        encoding="utf-8"
    )
    for name in (
        "resident_rayquery.vert.spv",
        "resident_rayquery_dielectric.frag.spv",
        "resident_sky.vert.spv",
        "resident_linear.comp.spv",
    ):
        shutil.copy2(bundle / name, root / name)
    if omit_secondary_exit:
        path = local / "resident_dielectric.glsl"
        source = path.read_text(encoding="utf-8")
        anchor = "                if(certify&&dielectricCandidateReject(candidateSlot,candidatePrimitive,P,D))continue;"
        assert source.count(anchor) == 1
        # In this one-volume test all nonprimary dielectric hits are its exit.
        injected = "                if(!primary&&!shadow&&dielectricEnabled(candidateSlot))continue;\n"
        path.write_text(source.replace(anchor, injected + anchor, 1), encoding="utf-8")
    path = local / "resident.frag"
    source = path.read_text(encoding="utf-8")
    if helper_probe:
        main = """void main(){
          uint slot=uint(gl_FragCoord.x)+1u;uint stack[8];stack[0]=slot;
          bool possible=dielectricOpaqueStackPossible(0u,stack,1u);
          DcInterval bounds[3];bool known=dielectricInstanceWorldBounds(slot,bounds);
          vec3 probeResult=vec3(possible?1.0:0.0,known?1.0:0.0,1.0);
          if(u.options.w < -1.0)probeResult+=residentDielectricCameraRadiance();
          rgb=vec4(probeResult,1.0);forwardDepth=0.;instanceId=0u;valid=0u;
        }"""
        path.write_text(replace_camera_probe_main(source, main), encoding="utf-8")
    out = root / "resident_rayquery_dielectric_camera.frag.spv"
    cmd = [
        str(compiler),
        "-V",
        "--target-env",
        "vulkan1.2",
        "--glsl-version",
        "460",
        "-DPR_RESIDENT_RAY_QUERY=1",
        "-DPR_RESIDENT_LINEAR=1",
        "-DPR_RESIDENT_DIELECTRIC=1",
        "-DPR_DIELECTRIC_CAMERA_PASS=1",
        "-DPR_STUDIO_AREA_GRID=2",
        str(path),
        "-o",
        str(out),
    ]
    result = subprocess.run(cmd, capture_output=True)
    (root / "compiler.log").write_bytes(result.stdout + result.stderr)
    if result.returncode:
        raise AssertionError((result.stdout + result.stderr).decode(errors="replace"))
    (root / "probe.json").write_text(
        json.dumps(
            dict(
                scope="test-only instrumentation; no production source mutation",
                helper_probe=helper_probe,
                deliberate_secondary_exit_omission=omit_secondary_exit,
                command=cmd,
                compiler_sha256=digest(compiler),
                shader_sha256=digest(out),
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    return root


@unittest.skipUnless(os.environ.get("PHYMEO_NATIVE_CANDIDATE_DLL"), "explicit opaque-stack native GPU slot")
class OpaqueStackDevice(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rows = []
        self.addCleanup(self.save)
        self.dll = Path(os.environ["PHYMEO_NATIVE_CANDIDATE_DLL"])
        self.bundle = self.dll.parent
        self.sources = Path(
            os.environ.get(
                "PHYMEO_NATIVE_OPAQUE_BOUNDS_SOURCE", RENDERING / "src/phymeo_rendering/backends/_shaders"
            )
        )
        self.compiler = Path(
            os.environ.get(
                "PHYMEO_NATIVE_CANDIDATE_GLSLANG",
                RENDERING.parent
                / "artifacts/rendering/g3-table/toolchain/glslang-16.6.0-windows-x86_64-release/bin/glslang.exe",
            )
        )
        self.assertTrue(self.compiler.is_file(), "explicit actual glslang required, no conditional skip")

    def save(self):
        output = os.environ.get("PHYMEO_NATIVE_CANDIDATE_OUTPUT")
        if output:
            p = Path(output) / self._testMethodName
            p.mkdir(parents=True, exist_ok=True)
            (p / "receipt.json").write_text(
                json.dumps(dict(test=self.id(), records=self.rows), indent=2), encoding="utf-8"
            )

    def shot(self, scene, frame, camera, *, shader_directory=None, camera_media=(), guides=False):
        row = {}
        self.rows.append(row)
        owner = None
        guide_values = None
        try:
            owner = NativeBackend(
                library_path=self.dll,
                shader_directory=shader_directory or self.bundle,
                device_index=1,
                validation=True,
                resident=True,
                shadow_mode="ray_query",
                linear_output=True,
                dielectric_mode="smooth",
                dielectric_camera_samples=4,
                dielectric_samples=1,
                dielectric_max_events=8,
                dielectric_camera_media=camera_media,
                dielectric_guides=guides,
                studio=StudioLighting(environment_radiance=0.5, panel_strength=0.0),
            ).open_scene(scene)
            owner.capture(frame, CaptureRequest(camera, RenderPath.RASTER, tuple(Channel)))
            raw = owner.read_linear_frame()
            rgb = np.frombuffer(raw["data"], "<f4").reshape(camera.height, camera.width, 4).copy()
            d = owner.diagnostics()["device"]
            row.update(device=d, raw_sha256=hashlib.sha256(raw["data"]).hexdigest(), rgb=rgb.tolist())
            self.assertEqual(d["resident_dielectric_info"]["fatal_flags"], 0)
            self.assertTrue(d["resident_dielectric_info"]["counters_valid"])
            self.assertTrue(np.isfinite(rgb).all())
            self.assertTrue((rgb[..., :3] >= 0).all())
            if guides:
                g = owner.read_denoising_guides(accumulated=False)
                a = np.frombuffer(g["data"], "<f4").reshape(camera.height, camera.width, 12)
                np.testing.assert_allclose(a[:, :, 3] + a[:, :, 8:12].sum(axis=-1), 1, atol=2e-4, rtol=0)
                guide_values = a.copy()
            return rgb, d, guide_values
        except BaseException as e:
            row["error"] = repr(e)
            raise
        finally:
            if owner:
                returned = False
                close_error = None
                try:
                    owner.close()
                    returned = True
                except BaseException as e:
                    close_error = e
                d = owner.diagnostics()["device"]
                stored = getattr(owner, "_close_error", None)
                row["closure"] = dict(
                    returned=returned,
                    error=repr(close_error) if close_error else None,
                    stored_error=repr(stored) if stored else None,
                    device=d,
                )
                self.assertTrue(returned)
                self.assertIsNone(close_error)
                self.assertIsNone(stored)
                self.assertTrue(d["closed"])
                self.assertEqual(d["resident_poisoned"], 0)
                for k in (
                    "validation_errors",
                    "validation_warnings",
                    "live_contexts",
                    "live_frames",
                    "live_resources",
                ):
                    self.assertEqual(d[k], 0, k)
                t = d["resident_telemetry"]
                self.assertEqual(t["allocation_count"], t["free_count"])
                self.assertEqual(t["device_local_bytes_current"], 0)
                self.assertEqual(t["host_visible_bytes_current"], 0)

    def test_actual_helper_external_submerged_touch_unknown_and_rotated_bounds(self):
        board = fixture.quad(self.root, "board", -0.2, 0.2, -0.2, 0.2, -5.0)
        meshes = [board]
        materials = [
            Material("board", (0.8,) * 3, 0.0, 1.0),
            DielectricMaterial("water", (1.0,) * 3, 0.0, 0.0, ior=1.0),
        ]
        instances = [Instance(21, board.id, "board", "board")]
        poses = {}
        half = math.sqrt(0.5)
        tiny = struct.unpack("<f", struct.pack("<I", 1))[0]
        cases = [
            ("outside", (-1,) * 3, (1,) * 3, Pose((0, 0, -2))),
            ("inside", (-1,) * 3, (1,) * 3, Pose((0, 0, -5))),
            ("touch", (-1,) * 3, (1,) * 3, Pose((0, 0, -4))),
            ("rotated-out", (-0.5,) * 3, (0.5,) * 3, Pose((3, 0, -5), (0, 0, half, half))),
            ("rotated-in", (-1,) * 3, (1,) * 3, Pose((0, 0, -5), (0, 0, half, half))),
            # The closed mesh must pass dielectric geometry validation. A subnormal
            # world translation reaches the helper's unsupported-input branch.
            ("unknown", (-1,) * 3, (1,) * 3, Pose((tiny, 0, -2))),
        ]
        for index, (name, low, high, pose) in enumerate(cases):
            mesh = fixture.box(self.root, name, low, high)
            meshes.append(mesh)
            instances.append(Instance(30 + index, mesh.id, "water", name))
            poses[name] = pose
        scene = VisualScene("opaque-bounds-probe", tuple(meshes), tuple(materials), tuple(instances))
        frame, camera = fixture.exposure(scene, width=6, height=1, poses=poses)
        directory = compile_variant(
            self.root / "probe", self.bundle, self.sources, self.compiler, helper_probe=True
        )
        rgb, _, _ = self.shot(scene, frame, camera, shader_directory=directory)

        def world_matrix(pose):
            return [(*row, position) for row, position in zip(_rotation(pose), pose.position_m)]

        board_bounds = exact_world_box((-0.2, -0.2, -5), (0.2, 0.2, -5), world_matrix(Pose()))
        expected = []
        for name, low, high, pose in cases:
            bounds = exact_world_box(low, high, world_matrix(pose))
            if name == "unknown":
                self.assertIsNone(bounds)
            expected.append((int(exact_possible(board_bounds, bounds)), int(bounds is not None), 1))
        np.testing.assert_array_equal(rgb[0, :, :3], np.array(expected))

    def test_omitted_hardware_exit_replays_and_legitimate_submerged_opaque_stays_valid(self):
        slab = fixture.slab_scene(
            self.root / "slab", ior=1.0, attenuation_color=(0.25, 0.5, 0.81), attenuation_distance=1.0
        )
        frame, camera = fixture.exposure(slab, width=2, height=2)
        normal, _, normal_guides = self.shot(slab, frame, camera, guides=True)
        altered = compile_variant(
            self.root / "missing-exit", self.bundle, self.sources, self.compiler, omit_secondary_exit=True
        )
        replay, replay_d, replay_guides = self.shot(
            slab, frame, camera, shader_directory=altered, guides=True
        )
        self.assertGreater(replay_d["resident_dielectric_main_precision_info"]["requests"], 0)
        self.assertGreater(replay_d["resident_dielectric_main_precision_info"]["paths_completed"], 0)
        np.testing.assert_allclose(replay, normal, rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(replay_guides, normal_guides, rtol=2e-5, atol=2e-6)
        volume = fixture.box(self.root, "volume", (-2, -2, -6), (2, 2, 1))
        board = fixture.quad(self.root, "submerged", -1.8, 1.8, -1.8, 1.8, -2.0)
        scene = VisualScene(
            "legitimate-submerged-opaque",
            (volume, board),
            (
                DielectricMaterial("water", (1.0,) * 3, 0.0, 0.0, ior=1.0),
                Material("board", (0.8,) * 3, 0.0, 1.0),
            ),
            (Instance(7, volume.id, "water", "water"), Instance(21, board.id, "board", "board")),
        )
        frame, camera = fixture.exposure(scene, width=2, height=2)
        _, d, _ = self.shot(scene, frame, camera, camera_media=(7,), guides=True)
        self.assertEqual(d["resident_dielectric_main_precision_info"]["requests"], 0)
        self.assertGreater(d["resident_dielectric_info"]["opaque_hits"], 0)


if __name__ == "__main__":
    unittest.main()
