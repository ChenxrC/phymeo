# BALL-M1 direct native JOINT motor transmission

Status: S0 TESTS_AUTHORED_UNEXECUTED. Parent alone owns execution and shared routing/publication.

## Frozen interface

`TyxTreeModel.joint_transmission: TyxJointTransmission | None` defaults to None.
The immutable static object has:
- `ids: int32[nu,6]`: actor, native joint, native joint type, qpos address, DOF address, width.
- `gear: float64[nu,6]`: original native gear, including all zero coefficients.
- `row_offsets: int32[nu+1]`, `dof_indices: int32[nnz]`, `moment: float32[nnz]`.
- Scalar rows contain one column; BALL rows contain all three native tangent columns.
  Actor order is unchanged; zero entries remain; nu<=32 and nnz<=96.

Mechanics inserts these five parameters immediately after act_values and before controls:
`transmission_enabled:i32, transmission_offsets:i32[1], transmission_dofs:i32[1], transmission_moment:f32[1], transmission_fields:f32[3]`.
The fixed-tree flag-zero callers alias existing parents/gravity/body_force buffers, allocate
nothing new, do not access aliases and retain their old arithmetic and three launches.
Floating kernels and solve signatures do not change.

New actual download `joint_transmission_fields: float32[W,nu,3]` contains clamped
control, raw scalar force, final scalar force. The existing actuator result is the complete
generalized force from this same mechanics invocation. Parent public receipt `.transmission`
uses schema `native-joint-motor-transmission-v1`, the five static arrays plus
`input_control, clamped_control, raw_force, scalar_force, generalized_force`.
Original input_control is explicitly bound to the base receipt control. No new activation state.

## Fixed qualification and gates

Predeclared main file: 11 cases x interpret/CUDA = 22 continuous nodes, each sparse worlds
(3,29), h=.001, 24 actual steps with drive/reversal/unload. Cases are x/y/z, oblique,
shared target, two ball branches, mixed scalar joints, clamps, disabled/zero gear,
quaternion sign covariance, and 32 actors. These cover the ten research groups; the
axis group is three explicit cases, lifecycle is in the transaction file.

Each step binds full native M/J/b/passive/applied, physical and Euler acceleration,
same-entry native successor and an independently advanced native trajectory. An independent
native-address CSR and scalar force law checks gear scatter and power. Native actor moment
and velocity are also read. No use of quaternion qpos as actuator length.
Original gates: force rtol3e-4/atol2e-4; q atol5e-5; v atol3e-4; time2e-6.
M/J and acceleration gates are the existing BALL table imported unchanged.
Explicit actual step forbids CPU mj_step/mj_forward. No extra TYX kernel.

Ten pre-device negatives: activation, affine BALL bias, JOINTINPARENT, nonzero gear tail,
possible contact, limit, dry friction, BALL spring, actor33, FREE.
One static node checks complete 32x3 CSR, owned raw gear and immutable arrays.
Transaction file: 8 nodes across both modes: checkpoint bytes/clone/CAS/partial reset
and actual successors; last-world status and late-readback faults after real computation;
bad last control preserves every world. Failed candidates cannot replace old receipt.
Total authored enumeration: 41 nodes, not an observed collection/result.

## Source scope and semantics

Only new joint-transmission module and the three authorized fixed-tree model/kernel/device
files change. Parent owns runtime/model/public receipt/wrapper ABI. Existing scalar-only
and scalar-actuated BALL-A/C/ROB2b paths retain their existing scope.
New direct BALL target: JOINT/NONE/FIXED/BIAS_NONE, na0; scalar NONE affine-bias may coexist.
Disabled raw force is zero before native force clamping, including positive clamp ranges.
Capacity and domain checks precede table/device allocations.

The installed consumer is a later authoring deliverable in the same allowed file list.
No import, collection, test, numerical probe, formatter, lint, build or install has run in this
lane. Tests-first is source ordering, not a fabricated RED result.

## Source implementation checkpoint

The four authorized product files now implement the same-stage CSR scatter. M/J/bias,
physical-M and Euler solves, quaternion integration and accepted-bank commit are unchanged.
The legacy actor block is preserved with only an enclosing flag-zero branch.

New device storage is four tracked buffers:
4*(nu+1) + 8*nnz + 12*W*nu bytes, excluding the existing mechanics storage.
This is exact declared capacity, not measured live memory. Only the actual three-column
field adds download bytes (12*W*nu) per step; static tables stay source-bound on HOST.
No new kernel or activation state is introduced. Buffer owners use the existing resource ledger.

Two formerly unsupported declarations are explicitly promoted by this scope: BALL1
ROTOR plus direct motor gear(1,2,3), and BALL-A's stateless source with its original
direct hinge motor retargeted to BALL. The NEW file preserves each exact XML/default
entry and checks two native steps in both modes (4 extra nodes). Parent alone retires
the corresponding old negative parameters. BALL-C's contact+BALL-motor negative remains.
Updated authored enumeration: 45 nodes; not a collection or execution result.

Parent text review found that the initial new helper only rejected FP32 overflow.
The existing scalar representation contract also rejects every nonzero coefficient whose
FP32 conversion is subnormal/zero. The helper now calls the same fp32 gate on every
complete native moment row before allocating final tables; the local import avoids a module
initialization cycle. Fixed y/z tiny-gear negatives (1e-45 with x=1) exercise the previously
uncovered columns before device allocation. No numerical gate changes. Authored count is now47.


## Authoring handoff

Current status: CODE_READY_TESTS_PENDING / AUTHORING_RELEASE. All product source and
fixed tests are complete in the isolated branch; no project execution was performed.
The initial S0 label above is retained as history, not the current implementation state.

The self-contained installed consumer is tests/installed/check_ball_joint_motor.py.
It uses the public compiler/runtime/control/observation/checkpoint API; no test helper
or private state bank is imported. Its explicit mixed BALL/hinge/slide source has direct
BALL gear(1,-2,.5), negative scalar gears and scalar affine bias; original nonzero q/v,
source controls, physical/step-M gates and sparse worlds (3,29) are retained.
The original 24-step drive/reversal/unload path is followed by checkpoint bytes,
actual successor, clone successor, restore successor, partial original reset and successor.
Counts are 27 actual main calls plus one clone call =56 accepted world steps per mode,
not inferred from ticks after restore. A bad last-world control must preserve every state.
Every step saves full/integration states, complete request/receipt/static map, same-entry
native dynamics and native successor, independent continuous CPU state and counters.
CPU step/forward is blocked only inside actual TYX step/integration observation;
the independent native oracle and explicitly full CPU observation remain separate.
Complete loaded phymeo module provenance must reside in --installed-root, with cwd,
script and sys.path free of checkout source entries. Original exceptions and prefixes
are saved; all runtime owners close. No performance claim or full MuJoCo coverage.

Pending parent-only commands, with its fixed environment/guard/evidence wrapper:
- pytest tests/mj_compat/test_mujoco_tyx_ball_joint_motor.py tests/mj_compat/test_mujoco_tyx_ball_joint_motor_transactions.py
  -m "not cuda" -q -x --tb=short -p no:cacheprovider (30 authored nodes).
- Same two files -m cuda (17 authored nodes).
- Parent-selected affected old scalar/BALL-A/C/normal/constraint compatibility,
  including precise retirement of the two obsolete negative parameters.
- After one new wheel build/install, copy the installed consumer outside the checkout:
  python check_ball_joint_motor.py --mode interpret --output ABSENT_ABSOLUTE_PATH
  --installed-root ABSOLUTE_INSTALL_TARGET; repeat mode cuda with a different fresh output.

Text-only checks performed: complete owned product diff/consumer read, exact interface
comparison, git diff --check and controlled file readback. No import/AST/lint/formatter,
collection, mathematical probe, test, native step, build or install was executed.
An initial file-write setup used an invalid .NET encoding overload before creating the
consumer; subsequent explicit UTF8-no-BOM chunk writes succeeded. This was file I/O,
not a product import/run; no result is claimed from it.

## Parent source qualification — 2026-11-12

The historical authoring labels above describe their original commits. The parent has now connected the public runtime route, typed joint-transmission receipt, checkpoint whitelist/binding, and fixed-tree mechanics call ABI. Product integration is cd895ead; transaction evidence encoding repair is 3541b1a7. No floating-kernel ABI or original physical tolerance changed.

Actual serial results in `artifacts/p65-parity-m1-assembly-20261112-01`:
- Run 010: 39 new main nodes passed before the first transaction failed during JSON saving of raw checkpoint bytes. The original failure and raw prefix remain. It was not a force, trajectory, checkpoint restore or native comparison failure.
- The NEW transaction saver now records the same complete checkpoint bytes as hex and retains the original checkpoint.bin. Run 013: all eight transaction nodes passed (4.76 s); the 39 already-green main nodes were not rerun. Thus the two source files have 47 qualified new nodes across their declared backend/negative matrix.
- Run 014: nine affected compatibility nodes passed (17.15 s), covering loaded/early BALL-C, fixed normal contact, condim1/minmu constraints and the still-unsupported BALL-contact-plus-direct-motor combination. This was a targeted compatibility selection, not a rerun of the old full suites.
- Runs 004/005 retain the first style failures. Import-only fixing and formatting gave final 008/009 clean checks. The transaction encoding edit passed 011/012. The standalone consumer's formatting is included in 015–020; its actual installed execution is still pending the combined wheel.

This accepts the finite source domain and preserves the original unsupported combinations. It does not claim FREE+BALL, BALL activation/contact motors, joint limits, full MuJoCo coverage, a performance advantage, G1 success or completion of P6.5. Final combined packaging and source-outside consumers remain required.

## Parent installed qualification — 2026-11-12 13:28

SOURCE_AND_INSTALLED_QUALIFIED. The combined product2f5f19d6 wheel has515 source/wheel/installed-identical members. Runs061/062 passed interpret/CUDA outside the source checkout, each27 main calls plus1 clone call and56 accepted worldsteps. Full same-entry dynamics, original native transmission/force/power, continuous trajectory, checkpoint/restore/reset and all312 loaded package origins passed. Complete64-event traces per backend are retained.

Run053's first consumer failure was the comparison of actual FP32 transmission bytes with the exact FP64 public receipt lift. Parent563e4798 changes only the consumer: require both declared dtypes, lift FP32 exactly to FP64, then compare exact encoded values. No numerical tolerance or product change. Runs059/060 static checks passed; original failed8-event trace remains. The wheel was not rebuilt because no product bytes changed.

See [combined batch report](p65-parity-m1-assembly-20261112.md) and artifacts/p65-parity-m1-assembly-20261112-01/installed-close.json. All prior domain exclusions remain; direct BALL contact/activation motors and FREE+BALL are not qualified.
