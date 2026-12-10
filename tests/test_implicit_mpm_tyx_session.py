import numpy as np
import pytest

from phymeo import ImplicitMPMTyxSession


@pytest.mark.cuda
@pytest.mark.tyx
@pytest.mark.parametrize("grid", ["dense", "fixed"])
def test_resident_mpm_free_fall_and_publication(grid):
    pytest.importorskip("newton")
    tx = pytest.importorskip("tyx")
    if not tx.cuda.is_available():
        pytest.skip("select the TYX MPM backend on CUDA")
    import newton

    from mpm_tyx import model_wp as wp

    builder = newton.ModelBuilder(up_axis=newton.Axis.Y)
    ImplicitMPMTyxSession.register_custom_attributes(builder)
    builder.add_particle_grid(
        pos=wp.vec3(0.0, 2.0, 0.0),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=2,
        dim_y=2,
        dim_z=2,
        cell_x=0.04,
        cell_y=0.04,
        cell_z=0.04,
        mass=1.0,
        jitter=0.0,
    )
    builder.add_ground_plane()
    from mpm_tyx import SolverImplicitMPM
    config = SolverImplicitMPM.Config()
    config.grid_type = grid
    if grid == "fixed":
        config.grid_padding = 3
        config.max_active_cell_count = 64
    session = ImplicitMPMTyxSession(builder.finalize(device="cuda:0"), config)
    initial = session.state
    initial_positions = initial.particle_q.numpy().copy()
    with pytest.raises(ValueError, match="dt"):
        session.step(float("nan"))
    assert session.steps == 0 and session.state is initial
    dt = 0.01
    next_state = session.step(dt)
    assert next_state is not initial
    assert session.step(dt) is initial
    assert session.time == pytest.approx(2 * dt)
    displacement = initial.particle_q.numpy() - initial_positions
    acceleration = -9.81
    # Two semi-implicit steps under uniform gravity: dx = g * (1 + 2) * dt².
    np.testing.assert_allclose(displacement[:, 1], 3 * acceleration * dt**2, atol=3e-6)
    # Newton 1.2.0rc3 fixed-grid CUDA reference, same eight particles and dt.
    expected_vy = ([-0.19626700, -0.19625205, -0.19625208, -0.19623590,
                    -0.19613022, -0.19614030, -0.19614029, -0.19614677]
                   if grid == "fixed" else 2 * acceleration * dt)
    np.testing.assert_allclose(initial.particle_qd.numpy()[:, 1], expected_vy, atol=3e-5)
    np.testing.assert_allclose(displacement[:, [0, 2]], 0, atol=2e-6)
    if grid == "fixed":
        # Change the frame duration and recording layout; both states are live inputs.
        assert session.step(2 * dt, substeps=2, project_outside=True) is initial
        assert session.step(2 * dt, substeps=2, project_outside=True) is initial
        assert session.time == pytest.approx(6 * dt) and session.steps == 6
        np.testing.assert_allclose(initial.particle_qd.numpy()[:, 1],
                                   [-0.5894456, -0.5894399, -0.5894399, -0.5894365,
                                    -0.58772194, -0.5876976, -0.5876976, -0.5876658], atol=3e-5)
