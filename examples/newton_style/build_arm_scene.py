"""Build two independently addressable instances from one fixed-base URDF."""

from pathlib import Path

from phymeo import sim


def main():
    urdf = Path(__file__).resolve().parents[2] / "tests/reference_newton/robot/arm.urdf"
    builder = sim.ModelBuilder(world_key=17)
    left = builder.add_urdf(urdf, name="left", base_position=(-0.5, 0, 0))
    right = builder.add_urdf(
        urdf, name="right", base_position=(0.5, 0, 0), actuated_joints=["slide"]
    )
    builder.set_initial_state(right, q=[0.25, 0.05], qd=[0, 0])
    builder.set_drive(left, kp=[10, 10], kd=1, effort_limit=[12, 8])
    builder.set_drive(right, kp=12, kd=1, effort_limit=8)
    model = builder.finalize(device="cpu")
    state, control = model.state(), model.control()
    control.set_joint_targets(right, q=[0.1])
    print(f"world {model.world_keys[0]}, Q={model.nq}, V={model.nv}, D={model.nd}")
    for handle in (left, right):
        print(
            handle.name,
            "base",
            model.instance(handle).base_position.tolist(),
            "q",
            state.joint_q[model.q_slice(handle)].tolist(),
            "target",
            control.freeze().target_q[model.drive_slice(handle)].tolist(),
        )


if __name__ == "__main__":
    main()
