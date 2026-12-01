"""Transactional particle or rigid stepping with one optional same-problem fallback."""

from dataclasses import replace
from numbers import Real

import numpy as np

from ..core.capabilities import ProblemSignature, Solver, SolverCapabilities, SolverFailure
from ..core.device_state import DeviceArticulationState
from ..core.result import StepReport, StepResult
from ..core.validation import finite_real
from ..core.verification import CandidateVerifier, VerificationReport
from .state_contract import state_contract


class Stepper:
    """Commit valid owned candidates, or return the unchanged original snapshot.

    This v0 gate independently checks shape, precision, finiteness, unit rigid
    quaternions and fixed-state invariants. A configured verifier independently
    checks physics; it is mandatory for any provider declared as learned.
    Hidden-state solvers are rejected until a snapshot/restore contract exists.
    allow_unmeasured explicitly permits structural-only acceptance when a backend
    supplies no normalized physical residual. The default remains strict.
    """

    def __init__(
        self,
        primary: Solver,
        fallback: Solver | None = None,
        *,
        required_features=(),
        gradient="unsupported",
        max_residual=1e-5,
        verifier: CandidateVerifier | None = None,
        allow_unmeasured: bool = False,
    ):
        if (
            isinstance(max_residual, (bool, np.bool_))
            or not isinstance(max_residual, Real)
            or not np.isfinite(max_residual)
            or max_residual < 0
        ):
            raise ValueError("max_residual must be finite and non-negative")
        self._solvers = (primary,) if fallback is None else (primary, fallback)
        self._required_features = frozenset(required_features)
        self._gradient = gradient
        self._max_residual = float(max_residual)
        self._verifier = verifier
        if not isinstance(allow_unmeasured, bool):
            raise ValueError("allow_unmeasured must be bool")
        self._allow_unmeasured = allow_unmeasured
        capabilities = primary.capabilities
        if not isinstance(capabilities, SolverCapabilities):
            raise TypeError("solver must declare SolverCapabilities")
        self._contract = state_contract(capabilities.state_kind)
        self._signature = primary.problem_signature()
        if not isinstance(self._signature, ProblemSignature):
            raise TypeError("solver must return a ProblemSignature")
        self._check_solvers()

    def _check_solvers(self, dtype=None):
        if self._verifier is not None:
            if self._verifier.state_kind != self._contract.kind:
                raise ValueError("verifier must retain the same state capability")
            signature = self._verifier.problem_signature()
            if not isinstance(signature, ProblemSignature) or signature != self._signature:
                raise ValueError("verifier must retain the same physical problem")
        for solver in self._solvers:
            if solver.problem_signature() != self._signature:
                raise ValueError("primary and fallback must retain the same physical problem")
            capabilities = solver.capabilities
            if not isinstance(capabilities, SolverCapabilities):
                raise TypeError("solver must declare SolverCapabilities")
            if capabilities.state_kind != self._contract.kind:
                raise ValueError("primary and fallback must retain the same state capability")
            if capabilities.provider_kind == "learned" and self._verifier is None:
                raise ValueError("learned providers require an independent verifier")
            if not self._required_features <= capabilities.features:
                raise ValueError("required capabilities are not supported by every solver")
            if self._gradient != "unsupported" and capabilities.gradient != self._gradient:
                raise ValueError("requested gradient capability is unavailable")
            if capabilities.history != "none":
                raise ValueError(
                    "solver history requires a snapshot/restore protocol not yet supported"
                )
            if dtype is not None and dtype.name not in capabilities.dtypes:
                raise ValueError("state dtype is not supported by every solver")

    def step_device_frame(self, model, state_in, inputs, dt, *, substeps: int) -> StepResult:
        """Advance resident state with constant inputs. The report describes the last
        substep; device diagnostics count every attempted, accepted and rejected substep.
        """
        if not isinstance(state_in, DeviceArticulationState):
            raise TypeError("frame submission requires a resident device state")
        if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
            raise ValueError("substeps must be a positive integer")
        self._check_solvers(np.dtype(np.float32))
        if len(self._solvers) != 1 or self._verifier is not None:
            raise ValueError("device stepping requires a device-native fallback/verifier contract")
        provider = self._solvers[0]
        if state_in._execution.solver is not provider:
            raise ValueError("device state belongs to a different solver")
        state_in._execution.validate_binding(model, state_in, inputs, dt)
        if not self._allow_unmeasured:
            return StepResult(state_in, StepReport(
                accepted=False, max_residual=None, max_constraint_error=None,
                validation_scope="structural", reason="physical residual unavailable; explicit allow_unmeasured required",
            ))
        if substeps == 1:
            return provider.step_device(model, state_in, inputs, dt)
        return provider.step_device_frame(model, state_in, inputs, dt, substeps=substeps)

    def step(self, model, state_in, inputs, dt) -> StepResult:
        if isinstance(state_in, DeviceArticulationState):
            return self.step_device_frame(model, state_in, inputs, dt, substeps=1)
        snapshot, owned_inputs, h = self._contract.snapshot(model, state_in, inputs, dt)
        self._check_solvers(self._contract.dtype(snapshot))
        primary_failure = None
        for index, solver in enumerate(self._solvers):
            candidate, report = self._attempt(solver, model, snapshot, owned_inputs, h)
            report = replace(report, fallback_used=index == 1, primary_failure=primary_failure)
            if candidate is not None:
                return StepResult(candidate, report)
            if index == 0:
                primary_failure = report.reason
        return StepResult(snapshot, report)

    def _attempt(self, solver, model, snapshot, inputs, dt):
        try:
            result = solver.step(
                model, self._contract._copy_state(snapshot), self._contract.copy_inputs(inputs), dt
            )
        except SolverFailure as error:
            return self._reject(str(error) or "solver rejected the step")
        if not isinstance(result, StepResult) or not isinstance(result.report, StepReport):
            return self._reject("malformed solver result")
        report = result.report
        if not isinstance(report.accepted, (bool, np.bool_)):
            return self._reject("invalid acceptance flag")
        if not report.accepted:
            return None, replace(
                report, reason=report.reason or "solver did not accept its candidate"
            )
        if (
            isinstance(report.iterations, (bool, np.bool_))
            or not isinstance(report.iterations, (int, np.integer))
            or report.iterations < 0
        ):
            return self._reject("invalid iteration count")
        if report.validation_scope not in ("residual", "structural", "independent"):
            return self._reject("invalid validation scope")
        unmeasured = report.max_residual is None or report.max_constraint_error is None
        if unmeasured and report.validation_scope != "structural":
            return self._reject("unmeasured errors require structural validation scope")
        if unmeasured and not self._allow_unmeasured and self._verifier is None:
            return self._reject("physical residual unavailable; explicit allow_unmeasured required")
        for value in (report.max_residual, report.max_constraint_error):
            if value is None:
                continue
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or value < 0
            ):
                return self._reject("invalid residual or geometric error")
        if report.max_residual is not None and report.max_residual > self._max_residual:
            return None, replace(
                report, accepted=False, reason="residual exceeds acceptance threshold"
            )
        candidate, reason = self._contract.candidate(result.state, snapshot, model)
        if candidate is None:
            return self._reject(reason)
        if self._verifier is not None:
            return self._verify(model, snapshot, inputs, dt, candidate, report)
        return candidate, report

    def _verify(self, model, snapshot, inputs, dt, candidate, report):
        def reject(reason):
            return None, replace(
                report,
                accepted=False,
                max_residual=float("inf"),
                reason=f"independent verification: {reason}",
            )

        try:
            checked = self._verifier.verify(
                model, self._contract._copy_state(snapshot), self._contract.copy_inputs(inputs), dt,
                self._contract._copy_state(candidate)
            )
        except SolverFailure as error:
            return reject(str(error) or "verifier rejected the step")
        if not isinstance(checked, VerificationReport):
            return reject("malformed verification report")
        if not isinstance(checked.accepted, (bool, np.bool_)):
            return reject("invalid verification acceptance flag")
        if not checked.accepted:
            return reject(checked.reason or "physical candidate rejected")
        try:
            residual = finite_real(checked.max_residual, "verification residual")
            geometric = finite_real(checked.max_constraint_error, "verification geometric error")
        except ValueError as error:
            return reject(str(error))
        if residual < 0 or geometric < 0:
            return reject("negative verification residual or geometric error")
        combined = replace(
            report,
            max_residual=max(float(report.max_residual or 0), residual),
            max_constraint_error=max(float(report.max_constraint_error or 0), geometric),
            validation_scope="independent",
        )
        if combined.max_residual > self._max_residual:
            return None, replace(
                combined,
                accepted=False,
                reason="independent verification: residual exceeds acceptance threshold",
            )
        return candidate, combined

    @staticmethod
    def _reject(reason):
        return None, StepReport(accepted=False, max_residual=float("inf"), reason=reason)
