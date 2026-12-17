"""Shared CPU and CUDA prediction schedule for a compiled multibody bank."""


def update_mass(model, bank):
    from ._src.smooth import com_pos, crb, kinematics, tendon, tendon_armature

    kinematics(model, bank)
    com_pos(model, bank)
    crb(model, bank)
    if model.ntendon:
        tendon(model, bank)
        tendon_armature(model, bank)


def update_motion(model, bank):
    from ._src.smooth import com_vel, rne

    update_mass(model, bank)
    com_vel(model, bank)
    rne(model, bank)
