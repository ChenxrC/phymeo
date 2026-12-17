import phymeo as ph


def step(case, dt=0.25):
    scene, state, inputs, program, settings, context = case
    with ph.SceneStepper(scene, program, settings, context, program.registry) as runtime:
        result = runtime.step(state, inputs, dt)
    assert result.report.accepted, result.report.reason
    return result
