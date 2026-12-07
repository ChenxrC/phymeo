model = builder.finalize(device=device)
a, out = model.state(), model.state()
control = model.control()
control.set_joint_targets(arm, q=[0.0, 0.0], feedforward=[0.1, 0.2])

with ph.solvers.SolverMuJoCo(model) as solver:
    for _ in range(1000):
        receipt = solver.step(a, out, control, contacts=None, dt=0.001)
        if not receipt.acceptance_known or not receipt.accepted[0]:
            raise RuntimeError(receipt.reason)
        a, out = out, a
    snapshot = a.read(fields=["joint_q", "joint_qd"], worlds=[17])
