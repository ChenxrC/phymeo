"""Execution planning for an owned model whose parameters stay fixed during stepping."""

from tyx.compat import warp as wp


def prepare_fixed_model(model, data):
    """Called once before capture for a private, immutable Phymeo model."""
    model._empty_constraint_system = bool(
        model.opt.run_collision_detection
        and model.nflex == 0
        and model.neq == 0
        and model.npair == 0
        and model.nxn_geom_pair_filtered.shape[0] == 0
        and not model.jnt_limited_ball_adr.size
        and not model.jnt_limited_slide_hinge_adr.size
        and not model.tendon_limited_adr.size
        and not model.dof_frictionloss.numpy().any()
        and not model.tendon_frictionloss.numpy().any()
        and model.callback.contactfilter is None
    )


def solve_without_rows(d):
    """With a fixed empty Jacobian, Ma is the smooth generalized force."""
    wp.copy(d.qacc, d.qacc_smooth)
    wp.copy(d.efc.Ma, d.qfrc_smooth)
    d.qfrc_constraint.zero_()
    d.solver_niter.zero_()
