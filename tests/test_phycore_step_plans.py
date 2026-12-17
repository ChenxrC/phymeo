"""Hot-path regression gates, independent of GPU speed and compiler-cache warmth."""

import os
from unittest.mock import Mock

import numpy as np
import pytest

from phymeo import compile_phymeo_native
from phymeo.builders.native_assembly import NativeAssetInstance, NativeJointInput


def _slider(algorithm, integrator):
    urdf = """<robot name="slider"><link name="base"/><link name="link">
    <inertial><mass value="1"/><inertia ixx=".1" iyy=".1" izz=".1" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size=".2 .2 .2"/></geometry></collision></link>
    <joint name="slide" type="prismatic"><parent link="base"/><child link="link"/>
    <axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="8" velocity="2"/></joint></robot>"""
    joint = NativeJointInput("slide", velocity=.8, kp=0., kd=0., damping=0., armature=.01, frictionloss=0.)
    return compile_phymeo_native(
        timestep=.001, gravity=(0, 0, 0), static_shapes=(), rigid_shapes=(), integrator=integrator,
        solver_options={"solver": algorithm, "jacobian": "dense"},
        assets=(NativeAssetInstance("arm", "slider.urdf", urdf_xml=urdf, drive_mode="scalar_pd", joints=(joint,)),),
    )


def _bind(binding, engine):
    options = dict(nconmax=32, njmax=64)
    if engine == "cpu":
        return binding.create_cpu_runtime(use_cpu_cg_default=False, **options)
    if not pytest.importorskip("tyx").cuda.is_available():
        pytest.skip("CUDA required")
    payload = None
    if engine == "native":
        from phymeo.backends.phycore_payload import PhyCorePayload

        manifest = os.environ.get("PHYMEO_PHYCORE_SOURCES")
        if not manifest:
            pytest.skip("native CUDA payload required")
        payload = PhyCorePayload.from_sources(manifest, device="cuda:0")
    return binding.create_phycore_runtime(payload=payload, use_mujoco_tyx=engine == "tyx", **options)


@pytest.mark.parametrize("engine,mode", [
    ("cpu", "direct"),
    pytest.param("tyx", "direct", marks=pytest.mark.cuda),
    pytest.param("tyx", "cuda_graph", marks=pytest.mark.cuda),
    pytest.param("native", "direct", marks=pytest.mark.cuda),
    pytest.param("native", "cuda_graph", marks=pytest.mark.cuda),
])
@pytest.mark.parametrize("algorithm,integrator", [("cg", "euler"), ("newton", "implicitfast")])
def test_damping_switch_and_partial_reset_reuse_hot_steps(engine, mode, algorithm, integrator, monkeypatch):
    pytest.importorskip("tyx")
    from mujoco_tyx._src import collision_driver, forward, solver

    template = _slider(algorithm, integrator)
    runtime = _bind(template.bind(2), engine)
    name = template.scalar_joint_bindings[0][0]
    graph = mode == "cuda_graph"
    try:
        storage = runtime.storage_binding()

        def velocity():
            return storage.borrow("qvel", runtime.active_bank).numpy(stream=storage.stream).copy().reshape(2)

        def step():
            ticket = runtime.begin_execution()
            runtime.enqueue_step(ticket, steps=1, execution_mode=mode)
            runtime.complete_execution(ticket)
            runtime.accept_execution(ticket)

        def reject_allocation(*args, **kwargs):
            pytest.fail("rebuilding the physical workspace on a hot step")

        def run(damping):
            # Both banks must observe the new flags before checking the hot path.
            for _ in range(2):
                step()
            if graph:
                before = runtime.execution_costs()
            elif engine != "native":
                plans = runtime._cpu_step_plans if engine == "cpu" else runtime._tyx_execution._plans
                assert len(plans) == 2
                owners = tuple(plans[i] for i in range(2))
            with monkeypatch.context() as patch:
                if not graph and engine != "native":
                    advances = [Mock(wraps=owner.advance) for owner in owners]
                    for owner, advance in zip(owners, advances, strict=True):
                        patch.setattr(owner, "advance", advance)
                patch.setattr(forward, "_euler_scratch", reject_allocation)
                patch.setattr(forward, "_implicit_scratch", reject_allocation)
                patch.setattr(solver, "create_solver_context", reject_allocation)
                patch.setattr(collision_driver, "create_collision_context", reject_allocation)
                for _ in range(4):
                    step()
            if graph:
                after = runtime.execution_costs()
                assert after["step_graph_captures"] == before["step_graph_captures"] == 2
                assert after["step_graph_replays"] - before["step_graph_replays"] == 4
            elif engine != "native":
                assert all(plans[i] is owners[i] for i in range(2))
                assert [advance.call_count for advance in advances] == [2, 2]
            assert runtime.scalar_drive_parameters()[name]["passive_damping"] == damping

        if graph:
            runtime.prepare_step_graph(steps=1)
        run(0.)
        np.testing.assert_allclose(velocity(), .8, atol=2.e-6, rtol=0)
        runtime.update_scalar_drive_parameters({name: {"passive_damping": 4.}})
        run(4.)
        factor = 1. / (1. + .001 * 4. / 1.01)
        previous = velocity()
        np.testing.assert_allclose(previous, .8 * factor ** 6, atol=2.e-6, rtol=0)
        runtime.reset(np.array([True, False]))
        np.testing.assert_array_equal(velocity()[1:], previous[1:])
        np.testing.assert_allclose(velocity()[0], .8, atol=2.e-6, rtol=0)
        run(4.)
        damped = velocity()
        np.testing.assert_allclose(damped, .8 * factor ** np.array([6, 12]), atol=2.e-6, rtol=0)
        runtime.update_scalar_drive_parameters({name: {"passive_damping": 0.}})
        run(0.)
        np.testing.assert_allclose(velocity(), damped, atol=2.e-6, rtol=0)
    finally:
        runtime.close()
