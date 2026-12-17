"""Two fixed native CUDA Graphs borrow the runtime's existing physical banks."""


class DirectCudaCommands:
    """Prepack individual CUDA launches for an observation on a fixed bank."""

    def __init__(self):
        self.banks = {}
        self.supported = True

    def run(self, index, stream, operation, *args, **kwargs):
        import tyx

        if (not self.supported or not hasattr(tyx.Graph, "is_recording")
                or tyx.Graph.is_recording() or stream.is_capturing):
            operation(index, *args, **kwargs)
            return
        commands = self.banks.get(index)
        if commands is None:
            commands = tyx.Graph(stream=stream, mode="launch_list", optimize=False)
            try:
                with commands:
                    operation(index, *args, **kwargs)
                commands.prepare_cuda_launches()
            except tyx.GraphCaptureError:
                commands.destroy()
                self.supported = False
                operation(index, *args, **kwargs)
                return
            except BaseException:
                commands.destroy()
                raise
            self.banks[index] = commands
        commands.replay(stream=stream)

    def close(self):
        for commands in self.banks.values():
            commands.destroy()
        self.banks.clear()


class PreparedStepGraphs:
    def __init__(self, runtime, steps, substep_commands=None):
        self.runtime = runtime
        self.steps = steps
        self.substep_commands = substep_commands
        self.graphs = []
        self.command_checks = []
        self.bank_copies = []
        self.fresh_steps = []
        self.control_binding = runtime._controls_binding
        self.command_check_replays = 0
        self.ready = False

    def prepare(self):
        runtime = self.runtime
        for index in (0, 1):
            copy = runtime._tx.Graph(stream=runtime._stream, mode='cuda_stream')
            self.bank_copies.append(copy)
            with copy:
                runtime._copy_integration(1 - index, index)
                if self.control_binding is not None:
                    self.control_binding.copy(1 - index, index, runtime._stream)
            graph = runtime._tx.Graph(stream=runtime._stream, mode='cuda_stream')
            self.graphs.append(graph)  # Retain even when capture or cleanup fails.
            with graph:
                runtime._enqueue_step_work(index, self.steps, record=False,
                                           substep_commands=self.substep_commands)
            if self.substep_commands is None:
                # A new, unedited ticket can prepare and advance its candidate
                # in one launch. Existing tickets must retain their staged writes.
                fresh = runtime._tx.Graph(stream=runtime._stream, mode='cuda_stream')
                self.fresh_steps.append(fresh)
                with fresh:
                    self.record_fresh(index)
        if self.steps == 1:
            for index in (0, 1):
                check = runtime._tx.Graph(stream=runtime._stream, mode='cuda_stream')
                self.command_checks.append(check)
                with check:
                    runtime._preserve_and_validate(index)
        self.ready = True

    def record_fresh(self, index, before_step=None):
        runtime = self.runtime
        runtime._validation.clear(runtime._stream)
        runtime._copy_integration(1 - index, index)
        if self.control_binding is not None:
            self.control_binding.copy(1 - index, index, runtime._stream)
        if before_step is not None:
            before_step(runtime._stream)
        runtime._enqueue_step_work(index, self.steps, record=False)

    def replay(self, index, *, fresh=False):
        if not self.ready:
            raise RuntimeError('fixed step Graph is not prepared')
        (self.fresh_steps if fresh else self.graphs)[index].replay()
        self.record_replay()

    def record_replay(self):
        self.runtime._graph_replays += 1
        bodies = self.runtime._body_observations
        if bodies is not None:
            bodies.kinematics_passes += 1
            bodies.publications += 1
        contacts = self.runtime._contact_observations
        if contacts is not None:
            contacts.extractions += 1
        if self.runtime._body_measurements is not None:
            self.runtime._body_measurements.evaluations += 1

    def close(self):
        self.ready = False
        while self.fresh_steps:
            self.fresh_steps[-1].destroy()
            self.fresh_steps.pop()
        while self.command_checks:
            self.command_checks[-1].destroy()
            self.command_checks.pop()
        while self.graphs:
            self.graphs[-1].destroy()
            self.graphs.pop()
        while self.bank_copies:
            self.bank_copies[-1].destroy()
            self.bank_copies.pop()
        self.control_binding = None
        self.substep_commands = None
        self.runtime = None
