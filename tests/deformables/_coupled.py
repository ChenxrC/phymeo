def arrays(state):
    return (
        state.particles.position,
        state.particles.velocity,
        state.rigid.position,
        state.rigid.orientation,
        state.rigid.velocity,
        state.rigid.angular_velocity,
    )
