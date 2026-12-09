import phymeo as ph

# 目标 API，HOST 单世界首轮
builder = ph.ModelBuilder(world_key=17)
arm = builder.add_urdf("tests/reference_newton/robot/arm.urdf")
builder.set_initial_state(arm, q=[0.0, 0.0], qd=[0.0, 0.0])
builder.set_drive(arm, kp=[10.0, 10.0], kd=[1.0, 1.0],
                  effort_limit=[12.0, 8.0])
model = builder.finalize(device="cpu")
a, out = model.state(), model.state()
control = model.control()
control.set_joint_targets(arm, q=[0.0, 0.0], feedforward=[0.1, 0.2])

options = ph.SolverOptions(
    contact_mode="none",
    precision="float64",
    require_all=False,
)

with ph.solvers.SolverArticulation(model, adapter="host_robot",
                                   options=options) as solver:
    for _ in range(1000):
        receipt = solver.step(a, out, control, None, dt=0.001)
        if not receipt.acceptance_known or not receipt.accepted[0]:
            raise RuntimeError(receipt.reason)
        a, out = out, a

    snapshot = a.read(fields=["joint_q", "joint_qd"], worlds=[17])
