"""Compile small inline MJCF fixtures through PHYMEO, without an MjModel."""

import json
import os
from pathlib import Path
from xml.etree import ElementTree

import pytest

from phymeo import compile_phymeo_native
from phymeo.builders.native_assembly import NativeAssetInstance, NativeJointInput


def compile_case(xml, *, dt=None, joints=()):
    """Keep the fixture's scene options on the PHYMEO compiler, not the asset."""
    root = ElementTree.fromstring(xml)
    option = root.find("option")
    settings = {}
    if option is not None:
        settings = dict(option.attrib)
        root.remove(option)
    gravity = tuple(map(float, settings.pop("gravity", "0 0 -9.81").split()))
    timestep = float(settings.pop("timestep", ".002"))
    integrator = settings.pop("integrator", "Euler").lower()
    for key in ("iterations", "ls_iterations"):
        if key in settings:
            settings[key] = int(settings[key])
    # The fixed child fixture requires separate link identities (the default here).
    compiler = root.find("compiler")
    if compiler is not None and compiler.get("fusestatic") == "false":
        del compiler.attrib["fusestatic"]
    asset = NativeAssetInstance(
        "fixture", "fixture.xml", model_xml=ElementTree.tostring(root), joints=joints,
        drive_mode="scalar_pd" if joints else "preserve",
        joint_defaults=(("kp", 0.), ("kd", 0.)) if joints else (),
    )
    return compile_phymeo_native(
        assets=(asset,), timestep=timestep if dt is None else dt,
        integrator=integrator, static_shapes=(), rigid_shapes=(),
        gravity=gravity, solver_options=settings,
    ).compilation


def robot_path(name):
    if name == "panda":
        import phymeo.builders
        return Path(phymeo.builders.__file__).parent / "panda_assets/panda.urdf"
    # Schema 4 payloads contain the Host and kernels, not robot assets.
    override = os.environ.get(f"PHYMEO_{name.upper()}_URDF")
    if override:
        return Path(override).resolve(strict=True)
    config = os.environ.get("PHYMEO_PHYCORE_SOURCES")
    if not config:
        pytest.skip("explicit robot asset source required")
    sources = json.loads(Path(config).read_text(encoding="utf-8-sig"))
    if name not in sources.get("robot_assets", {}):
        pytest.fail(f"set PHYMEO_{name.upper()}_URDF to supply the external robot")
    return Path(sources["robot_assets"][name])


def connection_plan(template):
    source = template.compilation.collision_source
    keys = []
    for name in ("fanuc::base_link", "fanuc::link_1"):
        rows = [row for row in source.geoms if row.body_name == name]
        assert len(rows) == 1
        keys.append(rows[0].key)
    return source.plan_exclusions((tuple(keys),), source_identity=source.identity)


def robot_template(name, *, legacy_scalar=False):
    robot = name.removesuffix("-explicit")
    if robot == "fanuc" and not legacy_scalar:
        # The scalar_pd adapter supplies motor defaults even for a bare URDF.
        # Exercise the same passive joints as SolverPhyCore(model) instead.
        from phymeo import sim
        from phymeo.sim._multibody_compiler import MultibodyModelCompiler

        builder = sim.ModelBuilder(gravity=(0., 0., -9.81))
        builder.add_urdf(robot_path(robot), name=robot)
        template = MultibodyModelCompiler.compile(builder.finalize(device="cuda:0"), .002).template
        record = template.compilation
        assert record.self_collision and len(record.geom_rows) == 7
        assert len(record.joints) == 6
        assert all(j.armature == j.frictionloss == j.kp == j.kd == 0. for j in record.joints)
        if name == "fanuc-explicit":
            template = template.with_collision_exclusions(connection_plan(template))
        return template
    joints = ()
    defaults = (("kp", 0.), ("kd", 0.))
    if robot == "panda":
        # Match the public URDF import. Panda specifies no rotor inertia
        # or dry friction. Preserve its authored passive damping.
        defaults += (("armature", 0.), ("frictionloss", 0.))
        # Zero violates joint4's upper bound (-0.0698 rad) and closes the
        # gripper. Start from the articulated contact benchmark's legal pose.
        joints = tuple(NativeJointInput(f"panda_joint{i}", position=q)
                       for i, q in enumerate((0., -.5, .25, -1.5, .25, 1.5, 0.), 1)) + (
            NativeJointInput("panda_finger_joint1", position=.015625),
            NativeJointInput("panda_finger_joint2", position=.015625),
        )
    # Apply only the test's explicit generalized force. The scalar adapter's
    # default PD gains would otherwise add feedback even at zero control.
    asset = NativeAssetInstance(
        robot, str(robot_path(robot)), drive_mode="scalar_pd", prepare_follower_drives=True,
        joints=joints, joint_defaults=defaults,
    )
    template = compile_phymeo_native(
        timestep=.002, gravity=(0., 0., -9.81), static_shapes=(), rigid_shapes=(),
        integrator="euler", assets=(asset,),
    )
    if name == 'fanuc-explicit':
        template = template.with_collision_exclusions(connection_plan(template))
    return template
