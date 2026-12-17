"""Fixed real CUDA Graph qualification over the frozen PhyCore Host/CUBIN."""
import numpy as np
import pytest
from phycore_cases import compile_case, robot_template
from test_phycore_runtime import CONTACT, SLIDER
from test_phycore_runtime import payload as payload

from phymeo import PhyCoreRuntime


def _graph_model(xml, dt=.01):
    return compile_case(xml, dt=dt)


@pytest.mark.cuda
def test_single_step_command_graph_preserves_state_and_rejects_nonfinite_force(payload, tmp_path):
    from phymeo.builders.native_assembly import NativeAssetInstance
    from phymeo.builders.scalar_phycore import compile_scalar_template

    inertia = '<inertial><mass value="1"/><inertia ixx=".2" iyy=".2" izz=".2" ixy="0" ixz="0" iyz="0"/></inertial>'
    links = ''.join(f'<link name="{name}">{inertia}<collision><geometry>'
                    f'<sphere radius=".05"/></geometry></collision></link>' for name in ('root', 'left', 'right'))
    joints = ''.join(f'<joint name="{name}_joint" type="revolute"><parent link="root"/><child link="{name}"/>'
                     f'<origin xyz="{x} 0 0"/><axis xyz="0 1 0"/><limit lower="-2" upper="2" effort="20" velocity="4"/></joint>'
                     for name, x in [('left', -.5), ('right', .5)])
    asset = NativeAssetInstance('robot', str(tmp_path / 'robot.urdf'), floating=True, drive_mode='scalar_pd',
                                urdf_xml=f'<robot name="robot">{links}{joints}</robot>')
    model = compile_scalar_template(asset, timestep=.002, gravity=(0,-9.81,0), statics=(),
                                    integrator='implicitfast', capture_visuals=False, capture_frames=True)
    with PhyCoreRuntime(model.compilation, payload=payload, contact_observations=True,
                         body_observations=True) as runtime:
        runtime.prepare_step_graph(steps=1)
        storage = runtime.storage_binding()
        start = runtime.snapshot()
        for value in (1., float('nan'), 2.):
            previous = runtime.active_bank
            ticket = runtime.begin_execution()
            dst = storage.borrow('qfrc_applied', runtime.writable_bank, write=True)
            force = np.zeros(dst.shape, np.float32)
            force[..., -1] = value
            dst.assign(force, stream=storage.stream)
            runtime.enqueue_update(ticket)
            if np.isnan(value):
                with pytest.raises(RuntimeError, match='non-finite.*qfrc_applied'):
                    runtime.complete_execution(ticket)
                runtime.discard_execution(ticket)
                assert runtime.active_bank == previous
                accepted = storage.borrow('qfrc_applied', previous).numpy(stream=storage.stream)
                assert accepted[0, -1] == 1.
            else:
                runtime.complete_execution(ticket)
                runtime.accept_execution(ticket)
                assert runtime.active_bank != previous
                np.testing.assert_array_equal(storage.borrow('qfrc_applied', runtime.active_bank).numpy(stream=storage.stream), force)
            current = runtime.snapshot()
            for name in ('time', 'qpos', 'qvel'):
                np.testing.assert_array_equal(current[name], start[name])
        costs = runtime.execution_costs()
        assert costs['command_check_replays_current_capture'] == 3
        assert costs['step_graph_replays'] == 0


def test_command_graph_destroy_retry_keeps_unreleased_handles():
    from unittest.mock import Mock

    from phymeo.backends._phycore_graph import PreparedStepGraphs

    runtime = Mock(spec_set=["_controls_binding"], _controls_binding=None)
    owner = PreparedStepGraphs(runtime, steps=1)
    first, second = Mock(), Mock()
    step = Mock()
    first.destroy.side_effect = [RuntimeError('busy'), None]
    owner.command_checks.extend([first, second])
    owner.graphs.append(step)
    with pytest.raises(RuntimeError, match='busy'):
        owner.close()
    second.destroy.assert_called_once_with()
    step.destroy.assert_not_called()
    assert owner.command_checks == [first] and owner.runtime is runtime
    owner.close()
    step.destroy.assert_called_once_with()
    second.destroy.assert_called_once_with()
    assert owner.runtime is None


@pytest.mark.parametrize("steps", [1, 2, 3, 5, 7, 8, 10, 16])
def test_prepared_graph_accepts_positive_cadence(steps):
    from contextlib import nullcontext
    from types import SimpleNamespace

    runtime = SimpleNamespace(_scope=nullcontext, _require_idle=lambda: None,
                              step_graph_ready=True,
                              _step_graphs=SimpleNamespace(steps=steps, substep_commands=None))
    assert PhyCoreRuntime.prepare_step_graph(runtime, steps=steps) is False


@pytest.mark.parametrize("steps", [0, -1, True, 2.5, "5"])
def test_graph_rejects_invalid_cadence(steps):
    with pytest.raises(ValueError, match="positive integer"):
        PhyCoreRuntime.prepare_step_graph(None, steps=steps)


@pytest.mark.cuda
def test_graph_substep_commands_use_the_current_bank(payload):
    import tyx as tx

    from phymeo.builders.native_assembly import NativeRigidShape
    from phymeo.builders.primitive_phycore import compile_phymeo_native

    @tx.kernel(gradient="unsupported")
    def feedback(qpos: tx.Array[tx.f32], qvel: tx.Array[tx.f32], force: tx.Array[tx.f32]):
        for world in tx.range(force.shape[0] // 6):
            force[6 * world] = -20.0 * qpos[7 * world] - 2.0 * qvel[6 * world]

    def commands(stream, substep, qpos, qvel, ctrl, qfrc_applied):
        feedback(qpos.reshape(-1), qvel.reshape(-1), qfrc_applied.reshape(-1),
                 stream=stream, mode="cuda")

    template = compile_phymeo_native(timestep=.002, gravity=(0., 0., 0.), static_shapes=(),
        rigid_shapes=(NativeRigidShape("sphere", "sphere", (.1,), (.3, 0., 0.), mass=1.),),
        integrator="euler")
    advances = []
    for mode in ("direct", "cuda_graph"):
        with PhyCoreRuntime(template.compilation, payload=payload, nworld=2) as runtime:
            if mode == "cuda_graph":
                runtime.prepare_step_graph(steps=5, substep_commands=commands)
            before = runtime.snapshot()["qpos"].copy()
            for _ in range(2):
                ticket = runtime.begin_execution()
                if mode == "cuda_graph":
                    runtime.enqueue_step(ticket, steps=5, execution_mode=mode)
                else:
                    runtime.enqueue_step(ticket, steps=5, substep_commands=commands)
                runtime.complete_execution(ticket)
                runtime.accept_execution(ticket)
            after = runtime.snapshot()["qpos"]
            assert np.all(after[:, 0] < before[:, 0])
            advances.append(after)
            assert runtime.execution_costs()["step_graph_replays"] == (2 if mode == "cuda_graph" else 0)
    np.testing.assert_allclose(advances[0], advances[1], atol=1e-6, rtol=0.)


@pytest.mark.cuda
@pytest.mark.parametrize('nworld', [1, 8, 64])
@pytest.mark.parametrize('model', [SLIDER, CONTACT], ids=['force', 'contact'])
def test_fixed_banks_direct_graph_reset_stream_and_gc(payload, nworld, model, monkeypatch):
    import gc

    import tyx as tx
    record = _graph_model(model)
    with PhyCoreRuntime(record, payload=payload, nworld=nworld, body_observations=True,
                        contact_observations=True) as direct, \
         PhyCoreRuntime(record, payload=payload, nworld=nworld, body_observations=True,
                        contact_observations=True) as captured:
        initial = captured.snapshot()
        assert captured.prepare_step_graph()
        assert not captured.prepare_step_graph()
        for name, value in captured.snapshot().items():
            np.testing.assert_array_equal(value, initial[name])
        assert captured.execution_costs()['body_observation_publications'] == 0
        gc.collect()
        def advance(runtime, mode):
            ticket = runtime.begin_execution()
            if model == SLIDER:
                storage = runtime.storage_binding()
                storage.borrow('qfrc_applied', runtime.writable_bank, write=True).assign(
                    np.full((nworld, 1), 2., np.float32), stream=storage.stream)
            runtime.enqueue_step(ticket, steps=4, execution_mode=mode)
            runtime.complete_execution(ticket)
            runtime.accept_execution(ticket)
        for _ in range(3):
            advance(direct, 'direct')
            with monkeypatch.context() as patch:
                patch.setattr(captured._native, '_step_runtime', lambda *a: (_ for _ in ()).throw(AssertionError('direct fallback')))
                patch.setattr(tx, 'empty', lambda *a, **k: (_ for _ in ()).throw(AssertionError('replay allocation')))
                advance(captured, 'cuda_graph')
            for field in ('qpos', 'qvel', 'time'):
                np.testing.assert_allclose(captured.snapshot()[field], direct.snapshot()[field], atol=1e-6, rtol=0)
            left, right = captured.storage_binding(), direct.storage_binding()
            for field in left.fields:
                if field.startswith('body_') or field in ('contact_count_by_world', 'contact_sample_time'):
                    actual = left.borrow(field, captured.active_bank).numpy(stream=left.stream)
                    expected = right.borrow(field, direct.active_bank).numpy(stream=right.stream)
                    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)
            if model == CONTACT:
                def contacts(runtime):
                    binding = runtime.storage_binding()
                    def read(name):
                        return binding.borrow(name, runtime.active_bank).numpy(stream=binding.stream)
                    count = int(read('contact_count')[0])
                    order = np.argsort(read('contact_world')[:count, 0])
                    return {name: read(name)[:count][order] for name in
                            ('contact_geom', 'contact_dim', 'contact_position',
                             'contact_distance', 'contact_wrench', 'contact_frame')}
                actual, expected = contacts(captured), contacts(direct)
                for field in actual:
                    np.testing.assert_allclose(actual[field], expected[field], atol=1e-6, rtol=0)
        assert captured.execution_costs()['step_graph_replays'] == 3
        if model == SLIDER:
            np.testing.assert_allclose(captured.snapshot()['qvel'], .12, atol=1e-6, rtol=0)
        mask = np.arange(nworld) % 2 == 0
        direct.reset(mask)
        captured.reset(mask)
        advance(direct, 'direct')
        advance(captured, 'cuda_graph')
        for field in ('qpos', 'qvel', 'time'):
            np.testing.assert_allclose(captured.snapshot()[field], direct.snapshot()[field], atol=1e-6, rtol=0)
        external = tx.CudaStream()
        try:
            captured.bind_stream(int(external.handle), owner=external)
            assert not captured.step_graph_ready
            captured.prepare_step_graph()
            advance(captured, 'cuda_graph')
            assert captured.execution_costs()['step_graph_captures'] == 4
            captured.bind_stream()
        finally:
            external.destroy()


@pytest.mark.cuda
def test_native_capture_does_not_advance_before_replay(payload):
    import tyx as tx
    record = _graph_model(CONTACT)
    with PhyCoreRuntime(record, payload=payload, body_observations=True,
                        contact_observations=True) as runtime:
        storage = runtime.storage_binding()
        ticket = runtime.begin_execution()
        bank = runtime.writable_bank
        before = storage.borrow('qpos', bank).numpy(stream=storage.stream)
        graph = tx.Graph(stream=storage.stream, mode='cuda_stream')
        try:
            with graph:
                runtime.enqueue_step(ticket, steps=4)
            np.testing.assert_array_equal(storage.borrow('qpos', bank).numpy(stream=storage.stream), before)
            graph.replay()
            runtime.complete_execution(ticket)
            runtime.accept_execution(ticket)
            np.testing.assert_allclose(runtime.snapshot()['time'], .04, atol=1e-7, rtol=0)
        finally:
            storage.stream.synchronize()
            graph.destroy()


@pytest.mark.cuda
def test_failed_capture_and_graph_close_retry_keep_native_owners(payload, monkeypatch):
    import tyx as tx
    record = _graph_model(SLIDER)
    runtime = PhyCoreRuntime(record, payload=payload, body_observations=True,
                             contact_observations=True)
    try:
        initial = runtime.snapshot()
        step = runtime._native._step_runtime
        calls = []
        def fail_second_bank(handle):
            calls.append(handle)
            if len(calls) == 5:
                raise RuntimeError('injected second Graph capture failure')
            return step(handle)
        with monkeypatch.context() as patch:
            patch.setattr(runtime._native, '_step_runtime', fail_second_bank)
            with pytest.raises(RuntimeError, match='second Graph capture failure'):
                runtime.prepare_step_graph()
        assert not runtime.step_graph_ready
        assert not runtime.storage_binding().stream.is_capturing
        for name, value in runtime.snapshot().items():
            np.testing.assert_array_equal(value, initial[name])
        runtime.prepare_step_graph()
        native_close = runtime._native._close_runtime
        closed = []
        def track_close(*args):
            closed.append(args)
            return native_close(*args)
        with monkeypatch.context() as patch:
            patch.setattr(runtime._native, '_close_runtime', track_close)
            patch.setattr(tx.Graph, 'destroy', lambda *a: (_ for _ in ()).throw(RuntimeError('Graph close failed')))
            with pytest.raises(RuntimeError, match='Graph close failed'):
                runtime.close()
        assert not closed
        assert all(handle is not None for handle in runtime._handles)
        runtime.close()
    finally:
        runtime.close()


@pytest.mark.cuda
def test_graph_stream_rollback_restores_fixed_execution(payload, monkeypatch):
    import tyx as tx

    from phymeo.builders.native_assembly import NativeRigidShape
    from phymeo.builders.primitive_phycore import compile_phymeo_native

    @tx.kernel(gradient="unsupported")
    def apply_force(force: tx.Array[tx.f32]):
        for index in tx.range(force.shape[0]):
            force[index] = 1.0 if index == 0 else 0.0

    def commands(stream, substep, qpos, qvel, ctrl, force):
        apply_force(force.reshape(-1), stream=stream, mode="cuda")

    template = compile_phymeo_native(
        timestep=.002, gravity=(0., 0., 0.), static_shapes=(),
        rigid_shapes=(NativeRigidShape("sphere", "sphere", (.1,), (0., 0., 0.), mass=1.),),
        integrator="euler",
    )
    with PhyCoreRuntime(template.compilation, payload=payload) as runtime:
        external = tx.CudaStream()
        try:
            runtime.prepare_step_graph(steps=7, substep_commands=commands)
            original = runtime.storage_binding().stream
            rebind = runtime._native._rebind_runtime
            calls = []
            def fail_second(handle, completed):
                calls.append(handle)
                if len(calls) == 2:
                    raise RuntimeError('injected native rebind failure')
                return rebind(handle, completed)
            with monkeypatch.context() as patch:
                patch.setattr(runtime._native, '_rebind_runtime', fail_second)
                with pytest.raises(RuntimeError, match='native rebind failure'):
                    runtime.bind_stream(int(external.handle), owner=external)
            assert runtime.storage_binding().stream is original
            assert runtime.step_graph_ready
            ticket = runtime.begin_execution()
            runtime.enqueue_step(ticket, steps=7, execution_mode='cuda_graph')
            runtime.complete_execution(ticket)
            runtime.accept_execution(ticket)
            snapshot = runtime.snapshot()
            np.testing.assert_allclose(snapshot['time'], .014, atol=1e-7, rtol=0)
            np.testing.assert_allclose(snapshot['qvel'][..., 0], .014, atol=1e-7, rtol=0)
        finally:
            external.destroy()


@pytest.mark.cuda
def test_graph_error_blocks_accept_and_discard_recovers(payload):
    with PhyCoreRuntime(_graph_model(SLIDER, .002), payload=payload, nworld=8,
                        body_observations=True, contact_observations=True) as runtime:
        runtime.prepare_step_graph()
        before = runtime.snapshot()
        storage = runtime.storage_binding()
        ticket = runtime.begin_execution()
        runtime.enqueue_step(ticket, steps=4, execution_mode='cuda_graph')
        # Fault injection at the supported compact-error boundary. Borrowed
        # native inputs require caller-validated finite data; deliberately
        # feeding NaN into the CUBIN is not a recoverable input contract.
        flags = storage.borrow('execution_error', runtime.observation_bank)
        error = np.zeros(flags.shape, np.int32)
        error[0] = 2  # Only set the finite-state bit. The last word is a Cholesky pivot.
        flags.assign(error, stream=storage.stream)
        with pytest.raises(RuntimeError, match='non-finite'):
            runtime.complete_execution(ticket)
        with pytest.raises(RuntimeError, match='completed'):
            runtime.accept_execution(ticket)
        runtime.discard_execution(ticket)
        for name, value in runtime.snapshot().items():
            np.testing.assert_array_equal(value, before[name])
        ticket = runtime.begin_execution()
        runtime.enqueue_step(ticket, steps=4, execution_mode='cuda_graph')
        runtime.complete_execution(ticket)
        runtime.accept_execution(ticket)
        assert runtime.snapshot()['time'][0] > 0


@pytest.mark.cuda
def test_graph_rebinding_memory_samples(payload):
    import gc

    import tyx as tx
    from cuda.bindings import driver
    record = _graph_model(CONTACT)
    external = tx.CudaStream()
    samples = []
    try:
        with PhyCoreRuntime(record, payload=payload, nworld=8, body_observations=True,
                            contact_observations=True) as runtime:
            for iteration in range(8):
                runtime.bind_stream(int(external.handle) if iteration % 2 else 0, owner=external)
                runtime.prepare_step_graph()
                ticket = runtime.begin_execution()
                runtime.enqueue_step(ticket, steps=4, execution_mode='cuda_graph')
                runtime.complete_execution(ticket)
                runtime.accept_execution(ticket)
                gc.collect()
                status, free, total = driver.cuMemGetInfo()
                assert int(status) == 0
                samples.append(dict(iteration=iteration, free_bytes=free, total_bytes=total,
                                    graph_captures=runtime.execution_costs()['step_graph_captures']))
        external.validate_context()
    finally:
        external.destroy()
    # Observational device-wide memory samples; other applications share this GPU.
    print('B5A_GRAPH_MEMORY', samples, flush=True)


def _robot_runtime(payload, name, nworld, *, sort_constraints=False):
    template = robot_template(name)
    return template.bind(nworld).create_phycore_runtime(
        payload=payload, nconmax=128, njmax=256, sort_constraints=sort_constraints,
        body_observations=True, contact_observations=True)


def _robot_observations(runtime):
    storage = runtime.storage_binding()
    return {name: storage.borrow(name, runtime.active_bank).numpy(stream=storage.stream)
            for name in storage.fields
            if name.startswith('body_') or name in ('contact_count_by_world', 'contact_sample_time')}


def _check_robot_reset(runtime, mask, before, initial):
    for field, value in runtime.snapshot().items():
        np.testing.assert_array_equal(value[~mask], before[field][~mask], err_msg=field)
        # enqueue_reset runs forward dynamics on the restored coordinates.
        # Contact reduction order can change for these two FP32 observations.
        # Every copied field and every unselected world must stay bitwise exact.
        if field in ("qacc", "qfrc_constraint"):
            eps = np.finfo(np.float32).eps
            np.testing.assert_allclose(value[mask], initial[field][mask], atol=32*eps, rtol=8*eps, err_msg=field)
        else:
            np.testing.assert_array_equal(value[mask], initial[field][mask], err_msg=field)


def _robot_advance(runtime, mode):
    ticket = runtime.begin_execution()
    storage = runtime.storage_binding()
    force = storage.borrow('qfrc_applied', runtime.writable_bank, write=True)
    force.assign(np.full(force.shape, .03, np.float32), stream=storage.stream)
    runtime.enqueue_step(ticket, steps=4, execution_mode=mode)
    runtime.complete_execution(ticket)
    runtime.accept_execution(ticket)


@pytest.mark.cuda
@pytest.mark.parametrize('name', ['panda', 'fanuc-explicit'])
@pytest.mark.parametrize('nworld', [1, 8, 64])
def test_robot_fixed_graph_banks_observations_and_masked_reset(payload, name, nworld, monkeypatch):
    import gc
    with (_robot_runtime(payload, name, nworld, sort_constraints=True) as direct,
          _robot_runtime(payload, name, nworld, sort_constraints=True) as captured):
        initial = captured.snapshot()
        initial_obs = _robot_observations(captured)
        assert captured.prepare_step_graph(steps=4)
        assert not captured.prepare_step_graph(steps=4)
        for field, value in captured.snapshot().items():
            np.testing.assert_array_equal(value, initial[field], err_msg=field)
        captures = captured.execution_costs()['step_graph_captures']
        assert captures == 2
        banks = []
        def replay():
            gc.collect()
            with monkeypatch.context() as patch:
                def no_fallback(*args):
                    raise AssertionError('robot Graph fell back to native direct step')
                patch.setattr(captured._native, '_step_runtime', no_fallback)
                _robot_advance(captured, 'cuda_graph')
            banks.append(captured.active_bank)
        for iteration in range(3):
            _robot_advance(direct, 'direct')
            replay()
            actual, expected = captured.snapshot(), direct.snapshot()
            assert np.all(np.any(actual['qvel'] != initial['qvel'], axis=1))
            np.testing.assert_allclose(actual['time'], (iteration + 1) * 4 * .002, atol=1e-7, rtol=0)
            for field in ('qpos', 'qvel', 'time'):
                np.testing.assert_allclose(actual[field], expected[field], atol=1e-6, rtol=0, err_msg=field)
            for field, value in _robot_observations(captured).items():
                np.testing.assert_allclose(value, _robot_observations(direct)[field], atol=1e-6, rtol=0, err_msg=field)
        assert banks[0] != banks[1] and banks[0] == banks[2]
        assert captured.execution_costs()['step_graph_replays'] == 3
        before, before_obs = captured.snapshot(), _robot_observations(captured)
        mask = np.arange(nworld) % 2 == 0
        captured.reset(mask)
        _check_robot_reset(captured, mask, before, initial)
        for field, value in _robot_observations(captured).items():
            np.testing.assert_array_equal(value[~mask], before_obs[field][~mask], err_msg=field)
            np.testing.assert_array_equal(value[mask], initial_obs[field][mask], err_msg=field)
        _robot_advance(direct, 'direct')  # independent uninterrupted reference
        replay()
        for field in ('qpos', 'qvel', 'time'):
            np.testing.assert_allclose(captured.snapshot()[field][~mask], direct.snapshot()[field][~mask], atol=1e-6, rtol=0)
        for field, value in _robot_observations(captured).items():
            np.testing.assert_allclose(value[~mask], _robot_observations(direct)[field][~mask], atol=1e-6, rtol=0, err_msg=field)
        before_forward = captured.snapshot()
        captured.forward()
        for field in ('qpos', 'qvel', 'time'):
            np.testing.assert_array_equal(captured.snapshot()[field], before_forward[field])
        captured.reset()
        direct.reset()
        replay()
        _robot_advance(direct, 'direct')
        for field in ('qpos', 'qvel', 'time'):
            np.testing.assert_allclose(captured.snapshot()[field], direct.snapshot()[field], atol=1e-6, rtol=0)
        assert captured.execution_costs()['step_graph_captures'] == captures
        assert captured.execution_costs()['step_graph_replays'] == 5


@pytest.mark.cuda
@pytest.mark.parametrize('name', ['panda', 'fanuc-explicit'])
def test_robot_graph_external_stream_rebuild_and_close(payload, name):
    import gc
    import weakref

    import tyx as tx
    from cuda.bindings import driver
    external = tx.CudaStream()
    runtime = None
    refs, samples = [], []
    try:
        runtime = _robot_runtime(payload, name, 1)
        storage = runtime.storage_binding()
        for iteration in range(4):
            runtime.bind_stream(int(external.handle) if iteration % 2 else 0, owner=external)
            runtime.prepare_step_graph(steps=4)
            refs.extend(weakref.ref(graph) for graph in runtime._step_graphs.graphs)
            gc.collect()
            _robot_advance(runtime, 'cuda_graph')
            np.testing.assert_allclose(runtime.snapshot()['time'], (iteration + 1) * .008, atol=1e-7, rtol=0)
            status, free, total = driver.cuMemGetInfo()
            assert int(status) == 0
            samples.append({'iteration': iteration, 'free_bytes': free, 'total_bytes': total})
        assert runtime.execution_costs()['step_graph_captures'] == 8
        assert runtime.execution_costs()['step_graph_replays'] == 4
        runtime.close()
        runtime.close()
        gc.collect()
        assert all(ref() is None for ref in refs)
        assert not runtime._banks and all(handle is None for handle in runtime._handles)
        with pytest.raises(RuntimeError, match='closed|stale|released'):
            storage.borrow('qpos', 0)
        external.validate_context()  # borrowed stream is not destroyed by runtime
        print('ROBOT_GRAPH_REBUILD_MEMORY', name, samples, flush=True)
    finally:
        if runtime is not None:
            runtime.close()  # A close failure must not destroy its borrowed stream.
        external.destroy()


@pytest.mark.cuda
@pytest.mark.parametrize('name', ['panda', 'fanuc-explicit'])
@pytest.mark.parametrize('nworld', [1, 8, 64])
def test_robot_graph_reset_without_direct_parity_prerequisite(payload, name, nworld, monkeypatch):
    """Graph consistency is separate from, and cannot waive, direct parity."""
    with (_robot_runtime(payload, name, nworld, sort_constraints=True) as runtime,
          _robot_runtime(payload, name, nworld, sort_constraints=True) as reference):
        initial, initial_obs = runtime.snapshot(), _robot_observations(runtime)
        runtime.prepare_step_graph(steps=4)
        reference.prepare_step_graph(steps=4)
        def advance(owner):
            with monkeypatch.context() as patch:
                def no_direct(*args):
                    raise AssertionError('reset Graph silently used native direct step')
                patch.setattr(owner._native, '_step_runtime', no_direct)
                _robot_advance(owner, 'cuda_graph')
        banks = []
        for _ in range(3):
            advance(runtime)
            advance(reference)
            banks.append(runtime.active_bank)
        assert banks[0] != banks[1] and banks[0] == banks[2]
        before, before_obs = runtime.snapshot(), _robot_observations(runtime)
        assert np.all(np.any(before['qvel'] != initial['qvel'], axis=1))
        reference_before, reference_obs = reference.snapshot(), _robot_observations(reference)
        for field in ('qpos', 'qvel', 'time'):
            np.testing.assert_allclose(before[field], reference_before[field], atol=1e-6, rtol=0,
                                       err_msg='before reset: ' + field)
        for field, value in before_obs.items():
            np.testing.assert_allclose(value, reference_obs[field], atol=1e-6, rtol=0,
                                       err_msg='before reset: ' + field)
        mask = np.arange(nworld) % 2 == 0
        runtime.reset(mask)
        _check_robot_reset(runtime, mask, before, initial)
        for field, value in _robot_observations(runtime).items():
            np.testing.assert_array_equal(value[~mask], before_obs[field][~mask], err_msg=field)
            np.testing.assert_array_equal(value[mask], initial_obs[field][mask], err_msg=field)
        advance(runtime)
        advance(reference)
        uninterrupted, uninterrupted_obs = reference.snapshot(), _robot_observations(reference)
        for field in ('qpos', 'qvel', 'time'):
            np.testing.assert_allclose(runtime.snapshot()[field][~mask], uninterrupted[field][~mask], atol=1e-6, rtol=0)
        for field, value in _robot_observations(runtime).items():
            np.testing.assert_allclose(value[~mask], uninterrupted_obs[field][~mask], atol=1e-6, rtol=0, err_msg=field)
        runtime.reset()
        for _ in range(3):
            advance(runtime)
        for field in ('qpos', 'qvel', 'time'):
            np.testing.assert_allclose(runtime.snapshot()[field], before[field], atol=1e-6, rtol=0)
        for field, value in _robot_observations(runtime).items():
            np.testing.assert_allclose(value, before_obs[field], atol=1e-6, rtol=0, err_msg=field)
        assert runtime.execution_costs()['step_graph_captures'] == 2
        assert runtime.execution_costs()['step_graph_replays'] == 7
