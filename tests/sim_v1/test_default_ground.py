"""Default Z-up ground is compiled and stepped with each world."""

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

import phymeo
from phymeo import sim
from phymeo.sim.ground import ensure_mjcf_ground


def ball(builder, **placement):
    body = sim.RigidBody((sim.Shape("ball", sim.Sphere(.1)),), sim.ShapeMass(density=1000))
    return builder.add_body(body, **placement)


@pytest.mark.parametrize("method, filename", [
    ("add_urdf", "arm.urdf"), ("add_mjcf", "arm.mjcf.xml"), ("add_usd", "arm.usda"),
])
def test_shared_plane_survives_multibody_import_and_replication(method, filename):
    if method == "add_usd":
        pytest.importorskip("pxr.Usd")
    template = sim.ModelBuilder()
    path = Path(__file__).resolve().parents[1] / "reference_newton" / "robot" / filename
    getattr(template, method)(path, name="arm", articulation=sim.ArticulationOptions())
    builder = sim.ModelBuilder()
    builder.add_ground_plane(height=-.25)
    builder.replicate(template, copy_count=2)
    model = builder.finalize()
    assert model.world_keys == (0, 1)
    assert tuple(c.world_key for c in model.terrain_colliders) == model.world_keys
    for world in model.world_keys:
        floor = model.find_instance("ground", world=world)
        np.testing.assert_array_equal(model.instance(floor).base_position, [0., 0., -.25])
    shapes = model.multibody_template.contact_shapes
    assert sum(s.name == "ground::surface" for s in shapes) == 1


def test_explicit_ground_supports_rigid_sphere_at_requested_height():
    builder = sim.ModelBuilder()
    builder.add_ground_plane(height=.25)
    ball(builder, base_position=(0, 0, .351), linear_velocity=(0, 0, -1))
    model = builder.finalize()
    solver = sim.RigidHostSolver(model)
    try:
        endpoint = model.state()
        assert solver.step(model.state(), endpoint, model.control(), .01).accepted == (True,)
        assert endpoint.joint_q[2] == pytest.approx(.35) and endpoint.contact_effort[2] > 0
    finally:
        solver.close()


def test_template_floor_height_and_material_survive_a_shared_destination_floor():
    material = sim.ContactMaterial(friction=.375)
    template = sim.ModelBuilder(ground_material=material)
    template.add_ground_plane(height=.25)
    template.add_particle((0, 0, 1), inverse_mass=1)
    builder = sim.ModelBuilder(world_key=7)
    builder.add_ground_plane(height=-.25)
    builder.add_particle((0, 0, 1), inverse_mass=1)
    builder.replicate(template, copy_count=2)
    particles = builder.finalize().particles
    assert particles.ground_heights == (-.25, .25, .25)
    assert particles.contact_materials == ((0., 0.), (.375, 0.), (.375, 0.))


def test_new_scene_has_stable_ground_per_world_and_raw_model_stays_explicit():
    assert phymeo.SceneBuilder is sim.SceneBuilder
    assert not sim.ModelBuilder().finalize().instances
    b = sim.SceneBuilder(world_keys=(10, 7))
    b.set_default_ground(False, world=7)
    first = b.finalize()
    ground = first.find_instance("ground", world=10)
    assert len(first.instances) == 1 and first.instance(ground).record.asset.fixed
    assert first.lookup(ground, "collider", "surface").source_name == "surface"
    assert b.finalize().find_instance("ground", world=10) is ground
    moving = ball(b, name="ball", world=10, base_position=(0, 0, 1))
    assert moving.index != ground.index
    next_model = b.finalize()
    assert next_model.find_instance("ground", world=10) is ground
    assert next_model.find_instance("ball", world=10) is moving
    assert next_model.nq == 7 and first.nq == 0
    assert not sim.SceneBuilder(default_ground=False).finalize().instances


def test_static_sloped_ground_and_designated_finite_terrain_replace_default():
    b = sim.ModelBuilder(world_keys=(1, 2, 3), default_ground=True)
    slope = b.add_body(sim.RigidBody((sim.Shape("physical", sim.Plane(), mass=False),), fixed=True),
                       world=1, base_position=(0, 0, 2),
                       base_orientation=(np.sin(.25), 0, 0, np.cos(.25)))
    block = b.add_body(name="terrain", motion="static", world=2)
    b.add_shape(block, sim.Box((4, 4, .5)), name="plate", mass=False)
    b.set_terrain(block)
    # A decorative plane or vertical physical wall cannot support a falling ball.
    wall = sim.Shape("wall", sim.Plane((1, 0, 0)), mass=False)
    decal = sim.Shape("decal", sim.Plane(), mass=False, collision=False, visual=True)
    b.add_body(sim.RigidBody((wall, decal), fixed=True), world=3, name="ground")
    model = b.finalize()
    assert [r.handle for r in model.instances if r.handle.world == 1] == [slope]
    assert [r.handle for r in model.instances if r.handle.world == 2] == [block]
    assert model.find_instance("ground_2", world=3)
    with pytest.raises(ValueError, match="static"):
        b.set_terrain(ball(b, world=3))


def test_added_particle_worlds_use_xpbd_ground_without_creating_rigid_instances():
    b = sim.SceneBuilder(world_key=1, ground_material=sim.ContactMaterial(friction=.25))
    for key in (2, 3):
        b.add_world(key)
    b.set_default_ground(False, world=1)
    b.add_ground_plane(world=2, height=.5)
    b.set_particle_contact_material(friction=.75, restitution=0, world=2)
    for key in b.world_keys:
        b.add_particle((0, 0, 1), inverse_mass=1, world=key)
    model = b.finalize()
    assert model.instances == () and model.terrain_colliders == ()
    assert model.particles.ground_heights == (None, .5, 0.)
    assert model.particles.contact_materials == ((0., 0.), (.75, 0.), (.25, 0.))


@pytest.mark.parametrize("ground", [True, False])
def test_rigid_solver_default_sphere_contacts_have_a_real_impulse(ground):
    builder = sim.SceneBuilder(default_ground=ground)
    ball(builder, base_position=(0, 0, .101), linear_velocity=(0, 0, -1))
    model = builder.finalize()
    solver = sim.RigidHostSolver(model)
    try:
        endpoint = model.state()
        receipt = solver.step(model.state(), endpoint, model.control(), .01)
        assert receipt.accepted == (True,)
        if ground:
            assert endpoint.joint_q[2] == pytest.approx(.1)
            assert endpoint.contact_effort[2] > 0
        else:
            assert endpoint.joint_q[2] < .1
            assert endpoint.contact_effort[2] == 0
    finally:
        solver.close()


def test_default_floor_preserves_the_moving_material_and_solver_limits():
    b = sim.SceneBuilder()
    sphere = sim.Shape("ball", sim.Sphere(.1), material=sim.ContactMaterial(friction=.25))
    b.add_body(sim.RigidBody((sphere,), sim.ShapeMass(density=1000)), base_position=(0, 0, 1))
    with pytest.raises(ValueError, match="E_RIGID_MATERIAL"):
        sim.RigidHostSolver(b.finalize())


@pytest.mark.parametrize("explicit", [None, "internal", "none"])
def test_authored_elevated_ground_supports_host_sphere_and_explicit_pair_wins(explicit):
    b = sim.SceneBuilder()
    moving = ball(b, base_position=(0, 0, .351), linear_velocity=(0, 0, -1))
    source = b.add_body(sim.RigidBody((sim.Shape("ice", sim.Plane(), mass=False),), fixed=True),
                        base_position=(0, 0, .25), name="terrain")
    terrain = b.lookup(source, "collider", "ice")
    if explicit is not None:
        b.add_pair(b.lookup(moving, "collider", "ball"), terrain, mode=explicit)
    model = b.finalize()
    assert model.terrain_colliders == (terrain,)
    solver = sim.RigidHostSolver(model)
    try:
        assert len(solver.pairs) == 1
        endpoint = model.state()
        assert solver.step(model.state(), endpoint, model.control(), .01).accepted == (True,)
        if explicit == "none":
            assert endpoint.joint_q[2] < .35 and endpoint.contact_effort[2] == 0
        else:
            assert endpoint.joint_q[2] == pytest.approx(.35) and endpoint.contact_effort[2] > 0
    finally:
        solver.close()


@pytest.mark.parametrize("ground", [True, False])
def test_native_cross_instance_drop_and_free_space(ground):
    mj = pytest.importorskip("mujoco")
    from phymeo.sim.interaction import compile_interaction_model

    b = sim.SceneBuilder(default_ground=ground)
    dynamic = ball(b, base_position=(0, 0, .4))
    model = b.finalize()
    profile = sim.MuJoCoWorldProfile(.001, (0., 0., 0.), False, contact_dim=1)
    binding = compile_interaction_model(model, profile=profile, contacts="cross-instance")
    native = binding.compilation.fresh_native_model()
    data = mj.MjData(native)
    data.qpos[:] = binding.initial.q
    mj.mj_step(native, data, nstep=700)
    assert data.time == pytest.approx(.7)
    if ground:
        assert .097 < data.qpos[2] < .101 and abs(data.qvel[2]) < .01
        assert data.ncon == 1
        owners = {gid: owner for gid, owner, _ in binding.geometries}
        assert {owners[g] for g in data.contact[0].geom} == {dynamic, model.find_instance("ground")}
        wrench = np.zeros(6)
        mj.mj_contactForce(native, data, 0, wrench)
        assert wrench[0] > 0
    else:
        assert data.ncon == 0 and data.qpos[2] < 0


def xml_world(body, settings=""):
    return ET.fromstring(f"<mujoco>{settings}<worldbody>{body}</worldbody></mujoco>")


def test_mjcf_ground_uses_physical_collision_and_preserves_authored_terrain():
    root = xml_world('<geom name="ground" type="plane" class="visual"/>'
                     '<body name="wall" euler="0 90 0"><geom type="plane"/></body>'
                     '<body name="moving"><freejoint/><geom type="box" size="1 1 1"/></body>',
                     '<default><default class="visual"><geom contype="0" conaffinity="0"/>'
                     '</default></default>')
    before = ET.tostring(root)
    assert ensure_mjcf_ground(root, enabled=False) is None
    assert ET.tostring(root) == before
    plane = ensure_mjcf_ground(root, contype=4, conaffinity=3)
    assert plane.get("name") == "ground_2" and plane.get("contype") == "4"
    assert ensure_mjcf_ground(root) is plane
    slope = xml_world('<frame quat=".96 .28 0 0"><body><geom name="hill" type="hfield" '
                      'hfield="terrain"/></body></frame>')
    before = ET.tostring(slope)
    assert ensure_mjcf_ground(slope).get("name") == "hill"
    assert ET.tostring(slope) == before
    mesh = xml_world('<body><geom name="hills" type="mesh" mesh="surface"/></body>')
    assert ensure_mjcf_ground(mesh, terrain_geom="hills").get("name") == "hills"
    with pytest.raises(ValueError, match="fixed collision"):
        ensure_mjcf_ground(root, terrain_geom="missing")
