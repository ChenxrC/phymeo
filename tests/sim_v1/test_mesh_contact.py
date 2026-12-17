"""Mesh surface contacts, rigid COM reactions and atomic publication."""

import numpy as np
import pytest

from phymeo import sim


@pytest.fixture(params=["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def device(request):
    tx = pytest.importorskip("tyx")
    if request.param != "cpu" and not tx.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


@pytest.fixture(params=["xpbd", "vbd"])
def method(request):
    return request.param


def test_rotating_face_leaving_clearance(device):
    """Panda pad, frame 27. Rotation defeats a single fixed separating plane."""
    from contextlib import ExitStack

    import tyx as tx

    from phymeo.backends._surface_query_kernels import query_surface

    v = np.array([[.36599082, .17349325, .7699767], [.3456781, .19593926, .77012396],
                  [.34547222, .14609022, .7692934], [.39565536, .19706434, .7704542]], np.float32)
    w = np.array([[.3662289, .17343342, .77009386], [.34593225, .19592643, .77003413],
                  [.34601125, .14637811, .769544], [.39573798, .19683623, .770434]], np.float32)
    # Both triangle orientations. Move the third point through the face.
    end = np.tile(w, (3, 1))
    end[8, 2] -= .001
    pairs = np.array([[0, 1, 2, 3, 0], [4, 5, 7, 6, 0], [8, 9, 10, 11, 0]], np.int32)
    args = [pairs, np.full(3, .0001, np.float32), np.tile(v, (3, 1)), end, np.zeros((3, 9), np.float32)]
    if device == "cpu":
        query_surface(3, *args, mode="cpu_llvm")
        result = args[-1]
    else:
        with ExitStack() as stack:
            arrays = [tx.cuda_array(a) for a in args]
            for a in arrays:
                stack.callback(a.free)
            query_surface(3, *arrays, mode="cuda")
            result = arrays[-1].to_numpy()
    np.testing.assert_array_equal(result[:, 0], [0., 0., 1.])


def sheet(pinned=(), speed=-2., fixed=False):
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.add_cloth_mesh([[0, 0, 0], [.3, 0, 0], [0, .3, 0]], [[0, 1, 2]], density=1000.,
                     thickness=.01, young_modulus=3000., poisson_ratio=.3, pinned=pinned)
    sphere = b.add_body(name="ball", pose=sim.Pose((.1, .1, .041)),
                        mass_properties=sim.ShapeMass(1000., target_mass=.15),
                        motion="static" if fixed else "dynamic",
                        linear_velocity=(0, 0, 0 if fixed else speed))
    b.add_shape(sphere, sim.Sphere(.04), name="surface")
    return b


def test_rigid_sphere_impulse_and_momentum(device, method):
    model = sheet().finalize(device=device)
    ball = model.particles.sphere_index("ball")
    a, out, u = model.state(), model.state(), model.control()
    with sim.solvers.create_solver(method, model) as solver:
        receipt = solver.step(a, out, u, dt=.001)
        assert receipt.status == sim.StepStatus.ACCEPTED
        hit, = receipt.diagnostics["mesh_contacts"]
        receipt.diagnostics.clear()
        assert receipt.diagnostics["mesh_contacts"] == (hit,)
        assert hit.kind == "sphere_triangle" and hit.nodes[0] == ball
        assert hit.weights == pytest.approx((1., -1/3, -1/3, -1/3))
        assert hit.normal_impulse == pytest.approx(.225, abs=1.e-6)
        np.testing.assert_allclose(out.velocity[:, 2], -.5, atol=2.e-6)
        assert out.position[ball, 2] - out.position[:3, 2].mean() == pytest.approx(.04, abs=2.e-7)
        mass = 1. / model.particles.model.inverse_mass
        np.testing.assert_allclose(mass @ (out.velocity - a.velocity), 0., atol=1.e-6)


def test_greedy_masks_match_sets_including_high_valence_fan():
    from phymeo.backends._elastic_elements import _color

    dense = np.random.default_rng(9).integers(0, 96, (1024, 4)).tolist()
    fan = [[0, j, j + 1, j + 2] for j in range(1, 320)]
    for groups in (dense, fan):
        for compact, reference in zip(_color(groups), _color(groups, sparse=True), strict=True):
            np.testing.assert_array_equal(compact, reference)


@pytest.mark.cuda
def test_contact_block_matches_separate_color_launches():
    """Cross two full 128-lane tiles and reuse each node in the next color."""
    from contextlib import ExitStack

    tx = pytest.importorskip("tyx")
    if not tx.cuda.is_available():
        pytest.skip("requires CUDA")
    from phymeo.backends._mesh_contact_kernels import project_colors, project_features

    rng = np.random.default_rng(15)
    width = 257
    offsets = np.array([0, width, 2*width, 2*width + 7], np.int32)
    count = int(offsets[-1])
    nodes = np.arange(4*width, dtype=np.int32).reshape(-1, 4)
    nodes = np.vstack([nodes, nodes[:, ::-1], nodes[:7]])
    rows = np.zeros((count, 9), np.float32)
    rows[:, :4] = [1., -.25, -.25, -.5]
    rows[:, 6] = 1.
    rows[:, 8] = .3
    initial = rng.normal(size=(4*width, 3)).astype(np.float32)
    with ExitStack() as stack:
        def upload(data):
            a = tx.cuda_array(data)
            stack.callback(a.free)
            return a

        common = (upload(np.arange(count, dtype=np.int32)), upload(nodes),
                  upload(rows), upload(np.ones(len(initial), np.float32)))
        expected = (upload(initial), upload(np.zeros((count, 4), np.float32)))
        actual = (upload(initial), upload(np.zeros((count, 4), np.float32)))
        for _ in range(4):
            for start, end in zip(offsets[:-1], offsets[1:]):
                project_features(int(end-start), int(start), *common, *expected, mode="cuda")
        project_colors(4, 3, upload(offsets), *common, *actual, mode="cuda")
        for left, right in zip(expected, actual, strict=True):
            assert np.any(left.to_numpy())
            np.testing.assert_array_equal(left.to_numpy(), right.to_numpy())


def test_fast_crossing_and_static_boundary(device, method):
    # Both endpoints of the uncorrected ball path are clear of the triangle.
    model = sheet((0, 1, 2), speed=-120.).finalize(device=device)
    a, out = model.state(), model.state()
    with sim.solvers.create_solver(method, model) as solver:
        receipt = solver.step(a, out, model.control(), dt=.001)
        assert receipt.status == sim.StepStatus.ACCEPTED, receipt
        np.testing.assert_array_equal(out.position[:3], a.position[:3])
        assert out.position[3, 2] == pytest.approx(.04, abs=2.e-7)
        assert out.velocity[3, 2] == pytest.approx(0., abs=2.e-5)
    model = sheet(fixed=True).finalize(device=device)
    a, out = model.state(), model.state()
    a.velocity[:3, 2] = 2.
    with sim.solvers.create_solver(method, model) as solver:
        receipt = solver.step(a, out, model.control(), dt=.001)
        assert receipt.status == sim.StepStatus.ACCEPTED
        np.testing.assert_array_equal(out.position[3], a.position[3])
        assert out.position[:3, 2].mean() == pytest.approx(.001, abs=2.e-7)


def test_batch_local_reset_and_pending_isolation(device, method):
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.replicate(sheet(), copy_count=2)
    model = b.finalize(device=device)
    with pytest.raises(KeyError):
        model.particles.sphere_index("ball")
    with sim.solvers.create_solver(method, model) as solver:
        batch = solver.batch_execution(timestep=.001)
        batch.enqueue_steps(1)
        assert batch.read_mesh_contacts() == ()
        assert batch.synchronize()
        hits = batch.read_mesh_contacts()
        assert [c.world for c in hits] == [0, 1]
        for hit in hits:
            assert hit.nodes[0] == model.particles.sphere_index("ball", world=hit.world)
        state = batch.read_state()
        batch.reset(np.array([True, False]))
        assert batch.read_mesh_contacts() == (hits[1],)
        for key, expected in ((0, model.state()), (1, state)):
            ids = list(model.particles.world_indices[key])
            np.testing.assert_array_equal(batch.read_state().position[ids], expected.position[ids])
            np.testing.assert_array_equal(batch.read_state().velocity[ids], expected.velocity[ids])


def test_edge_interior_collision_and_filter(device, method):
    # The nearest features are interiors of skew edges. No vertex reaches a face.
    points = [[-.2, 0, 0], [.2, 0, 0], [0, -.2, -.2], [0, -.2, .011],
              [0, .2, .011], [.2, 0, .211]]
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.add_cloth_mesh(points, [[0, 1, 2], [3, 4, 5]], density=1000., thickness=.01,
                     young_modulus=3000., poisson_ratio=.3, self_contact_distance=.01)
    model = b.finalize(device=device)
    a, out = model.state(), model.state()
    a.velocity[3:, 2] = -2.
    with sim.solvers.create_solver(method, model) as solver:
        receipt = solver.step(a, out, model.control(), dt=.001)
        assert receipt.status == sim.StepStatus.ACCEPTED
        hit, = receipt.diagnostics["mesh_contacts"]
        assert hit.kind == "edge_edge" and hit.weights == pytest.approx((.5, .5, -.5, -.5))
        assert hit.normal_impulse > 0 and abs(hit.separation) < 2.e-7


def folded(device, gap):
    path = [(-.1,0.),(0.,0.),(.1,0.),(.14,.06),(.1,.12),(.0,.045),(-.04,.011)]
    xyz = [(x, y*(1 if i<4 else .6), z)
           for i, (x,z) in enumerate(path) for y in (-.05,.05)]
    faces = [[i,i+2,i+1] for i in range(0,12,2)]+[[i+1,i+2,i+3] for i in range(0,12,2)]
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.add_cloth_mesh(xyz, faces, density=1000.,thickness=.001,young_modulus=32000.,poisson_ratio=.3,
                     pinned=tuple(range(10)),self_contact_distance=gap)
    return b.finalize(device=device)


def test_folded_connected_membrane(device, method):
    for gap in (0., .01):
        model = folded(device, gap)
        a, out, u = model.state(), model.state(), model.control()
        a.velocity[10:, 2] = -2.
        kinds = set()
        with sim.solvers.create_solver(method, model) as solver:
            for _ in range(8):
                receipt = solver.step(a, out, u, dt=.001)
                assert receipt.status == sim.StepStatus.ACCEPTED, receipt
                kinds.update(c.kind for c in receipt.diagnostics["mesh_contacts"])
                a, out = out, a
                if gap:
                    assert a.position[-2:, 2].min() >= gap - 2.e-7
        if gap:
            assert "vertex_triangle" in kinds
        else:
            assert not kinds and a.position[-2:, 2].max() < 0.


def test_rejection_never_publishes_an_impossible_fixed_overlap(device, method):
    model = sheet((0, 1, 2), fixed=True).finalize(device=device)
    a, out = model.state(), model.state()
    a.position[3, 2] = .039
    out.position.fill(9.)
    with sim.solvers.create_solver(method, model, iterations=3) as solver:
        receipt = solver.step(a, out, model.control(), dt=.001)
        assert receipt.status == sim.StepStatus.REJECTED
        assert receipt.diagnostics["mesh_contacts"] == ()
        np.testing.assert_array_equal(out.position, 9.)
        a.position[3, 2] = .041
        assert solver.step(a, out, model.control(), dt=.001).status == sim.StepStatus.ACCEPTED


def test_reject_unsupported_motion_and_negative_clearance():
    b = sim.ModelBuilder()
    with pytest.raises(ValueError, match="self_contact_distance"):
        b.add_soft_mesh([], [], density=1., young_modulus=10., poisson_ratio=.3, self_contact_distance=-1.)
    b.add_cloth_mesh([[0, 0, 0], [.3, 0, 0], [0, .3, 0]], [[0, 1, 2]], density=1000.,
                     thickness=.01, young_modulus=3000., poisson_ratio=.3)
    spinning = b.add_body(name="ball", mass_properties=sim.ShapeMass(1000.), angular_velocity=(1, 0, 0))
    b.add_shape(spinning, sim.Sphere(.04), name="surface")
    with pytest.raises(ValueError, match="zero spin"):
        b.finalize(device="cpu")


def test_sphere_floor_radius_in_mixed_world(device, method):
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.add_ground_plane()
    b.add_cloth_mesh([[1, 0, .2], [1.3, 0, .2], [1, .3, .2]], [[0, 1, 2]],
                     density=1000., thickness=.01, young_modulus=3000., poisson_ratio=.3)
    ball = b.add_body(name="ball", pose=sim.Pose((0, 0, .041)), linear_velocity=(0, 0, -2),
                      mass_properties=sim.ShapeMass(1000., target_mass=.15))
    b.add_shape(ball, sim.Sphere(.04), name="surface")
    model = b.finalize(device=device)
    a, out = model.state(), model.state()
    with sim.solvers.create_solver(method, model) as solver:
        receipt = solver.step(a, out, model.control(), dt=.001)
        assert receipt.status == sim.StepStatus.ACCEPTED, receipt
        assert receipt.diagnostics["mesh_contacts"] == ()
        hit, = receipt.diagnostics["contacts"]
        assert hit.particle_a == model.particles.sphere_index("ball")
        assert hit.normal_impulse == pytest.approx(.3, abs=2.e-6)
        assert out.position[hit.particle_a, 2] == pytest.approx(.04, abs=1.e-7)


def test_two_meshes_slide_and_conserve_momentum(device, method):
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    params = dict(density=1000., thickness=.01, young_modulus=3000., poisson_ratio=.3,
                  contact_distance=.01, friction=.25)
    b.add_cloth_mesh([[-.6, -.4, 0], [.6, -.4, 0], [0, .8, 0]], [[0, 1, 2]], **params)
    b.add_cloth_mesh([[-.1, 0, .011], [.1, 0, .011], [0, .1, .011]], [[0, 1, 2]], **params)
    m = b.finalize(device=device)
    a, out = m.state(), m.state()
    a.velocity[3:] = [2., 0., -2.]
    with sim.solvers.create_solver(method, m) as solver:
        assert "inter_mesh_contact" in solver.capabilities.features
        r = solver.step(a, out, m.control(), dt=.001)
        assert r.status == sim.StepStatus.ACCEPTED, r.reason
        hits = r.diagnostics["mesh_contacts"]
        assert len(hits) == 3
        for h in hits:
            assert h.separation >= -2.e-7
            assert h.normal_impulse > 0
            assert np.linalg.norm(h.tangent_impulse) == pytest.approx(.25*h.normal_impulse, abs=2.e-6)
            assert np.dot(h.normal, h.tangent_impulse) == pytest.approx(0., abs=2.e-6)
        mass = 1. / m.particles.model.inverse_mass
        np.testing.assert_allclose(mass @ (out.velocity-a.velocity), 0., atol=1.e-6)
        assert np.all(out.velocity[3:, 0] < 2.)
        assert np.all(out.velocity[:3, 0] > 0.)
        assert np.all(out.velocity[:3, 2] < 0.)


def test_surface_device_witnesses_against_fp64_and_overflow_retry(device):
    """Deliberately exceed the 64-record scratch on both devices."""
    from phymeo.backends._mesh_contacts import SurfaceQuery
    from phymeo.geometry.surface_features import closest_point_triangle, closest_segment_segment

    rng = np.random.default_rng(512)
    x = rng.uniform(-.2, .2, size=(3 + 120*5, 3)).astype(np.float32)
    faces = np.arange(3, 363).reshape(-1, 3)
    edges = np.arange(363, len(x)).reshape(-1, 2)
    query = SurfaceQuery([("vertex_triangle", [0], faces, .8, 0., None, None),
                          ("edge_edge", [(1, 2)], edges, .8, 0., None, None)])
    m = sheet(speed=0.).finalize(device=device)
    with sim.solvers.SolverXPBD(m) as soft:
        assert soft.step(m.state(), m.state(), m.control(), dt=.001).status == sim.StepStatus.ACCEPTED
        backend = soft._backend._worlds[0].backend
        hits = query.combined(backend, x, x)
        assert len(hits) == 240
        repeat = query.combined(backend, x, x)
        assert [h[2] for h in hits] == [h[2] for h in repeat]
        for sep, kind, ids, row, _ in hits:
            p = x[ids].astype(float)
            ref = (closest_segment_segment(p[:2], p[2:]) if kind == "edge_edge"
                   else closest_point_triangle(p[0], p[1:]))
            assert sep + .8 == pytest.approx(ref.distance, abs=2.e-6)
            np.testing.assert_allclose(row[:4] @ p, ref.first-ref.second, atol=2.e-6)
            np.testing.assert_allclose(row[4:7] * ref.distance, ref.first-ref.second, atol=2.e-6)


@pytest.mark.parametrize("kind", ["vertex_triangle", "edge_edge"])
def test_swept_leaf_bounds_match_unpruned_queries(device, kind):
    from phymeo.backends._mesh_contacts import SurfaceQuery

    # A partial last leaf and disjoint endpoints. The two sets cross mid-step.
    n = 1025
    p = np.zeros((n, 3), np.float32)
    p[:, 0] = .01*np.arange(n)
    left = np.arange(n)
    if kind == "edge_edge":
        left = np.column_stack((left, left+n))
    right = np.arange(2*n, 5*n).reshape(n, 3)
    x = np.vstack((p+[.001, .001, 0], p+[.001, -.001, 0],
                   (p[:, None]+np.array([[0, 0, 0], [.003, 0, 0], [0, .003, 0]])).reshape(-1, 3)))
    if kind == "edge_edge":
        right = right[:, :2]
    x = x.astype(np.float32)
    x[2*n:, 2] = .01
    end = x.copy()
    end[2*n:, 2] = -.01

    def group(nodes):
        return kind, nodes, right, .0005, 0., None, None

    query = SurfaceQuery([group(left)])
    small = SurfaceQuery([group(block) for block in np.array_split(left, 21)])
    m = sheet(speed=0.).finalize(device=device)
    with sim.solvers.SolverXPBD(m) as solver:
        assert solver.step(m.state(), m.state(), m.control(), dt=.001).status == sim.StepStatus.ACCEPTED
        backend = solver._backend._worlds[0].backend
        assert not query.combined(backend, x, x)
        hits = query.combined(backend, x, end)
        expected = small.combined(backend, x, end)
        assert query._bounds and not small._bounds
        assert len(hits) == len(expected) == n
        assert [r[2] for r in hits] == [r[2] for r in expected]
        np.testing.assert_array_equal([r[3] for r in hits], [r[3] for r in expected])
        assert not query.combined(backend, end, end)


def test_near_parallel_pressure_witness(device):
    # Frozen input pairs from the convex press unloading near 0.1 mm.
    # Endpoint distances straddle the 0.2 micrometre acceptance band.
    from phymeo.backends._mesh_contacts import SurfaceQuery

    samples = np.array([
        [[.035, .045, .099542730], [-.000367032, .099844299, .09881638],
         [-.00052758, -.000054908, .099593356], [.10002563, .10012049, .099374577]],
        [[.035, .045, .099637255], [-.000338285, .099796928, .098921761],
         [-.000430758, .000034434, .099714026], [.09999904, .10010666, .099429734]],
        [[.035, .045, .09973213], [-.00031265, .09975628, .09903497],
         [-.00033285, .00012449, .09982911], [.09997205, .10009492, .09948541]],
        [[.035, .045, .09982827], [-.00028758, .09971991, .09915761],
         [-.00023511, .00020963, .09994593], [.0999449, .10008075, .09954415]],
        # Rotating away. The initial witness alone is inconclusive.
        [[.035, .045, .100022435], [-.00024378844, .0996671319, .0994226858],
         [-.00004543585, .0003673611, .100173458], [.0998907462, .100052118, .0996656418]],
        [[.035, .045, .10011951], [-.0002250906, .099651605, .099562511],
         [.00004405477, .000438017, .10028426], [.099863969, .10003776, .099727876]],
    ], np.float32)
    query = SurfaceQuery([("vertex_triangle", [0], [[1, 2, 3]], .0001, 0., None, None)])
    model = sheet(speed=0.).finalize(device=device)
    with sim.solvers.SolverXPBD(model) as solver:
        assert solver.step(model.state(), model.state(), model.control(), dt=.001).status == sim.StepStatus.ACCEPTED
        backend = solver._backend._worlds[0].backend
        for start, end in zip(samples[::2], samples[1::2], strict=True):
            p, a, b, c = end.astype(float)
            normal = np.cross(b-a, c-a)
            distance = abs((p-a) @ normal) / np.linalg.norm(normal)
            rows = query.combined(backend, start, end)
            assert len(rows) == int(distance <= .0001002)
