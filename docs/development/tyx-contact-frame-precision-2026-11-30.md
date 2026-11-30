# Contact frame and reference precision

The original moving M16 state at .003 s exposed independent force-balance
residuals up to 1.65e-5, above the unchanged 2e-6 bound. Its geometry certificates
and acceleration bounds passed. This change repairs two intermediate precision
losses, with the original physical model, solver iterations and tolerances intact.

The query already retains a high/low feature axis. Previously manifold assembly
used only its rounded normal, then normalized and built tangent axes in FP32.
The new scoped query view carries the retained axis and its validity marker.
Compaction consumes it only for a successfully corrected feature; ordinary
query and native box contacts initialize their own high/zero-low axes. Frame
normalization, tangent construction, cross products and Jacobian projection use
compensated FP32 arithmetic, including low bits in tangent-axis branch selection.
The published Jacobian remains FP32 and is used consistently in J*v.

Original binary64 static material coefficients are compiled once into a bounded,
deduplicated high/low table. This includes priority and solmix rules, solref
fallbacks, original solimp clamps, K/B, inverse weight and friction. Body IDs do
not identify a material; inverse weights do. Both temporary compilation storage
and device storage have explicit memory admission. No current state, narrow
phase, force or CPU dynamics solution enters this compilation. Dynamic impedance
and reference acceleration still run in TYX CUDA. Integer impedance exponents
1..16 retain compensated intermediates; other powers retain FP32 transcendental
evaluation of the same piecewise law and are not claimed to have double precision.
R, D, friction, mu, aref and J remain FP32 outputs; diagnostic frame/law low lanes
are owned buffers and included in workspace memory accounting.

New tests use eight retained failing contacts, rotations/translations, axis
rescaling and both tangent branch boundaries. They check an independent
orthonormal frame, lever Jacobian and reference acceleration. Direct compaction
tests check stale feature-axis exclusion, box fallback and overflow. Existing
three low-lane lever fixtures are retained: their independent expected frame is
now normalized instead of using the historical rounded frame, with the original
1e-9 lever requirement preserved. Noninteger and larger exponent material cases
are compared with native reference rows.

The complete fixed-state audit improves but does not fully qualify the engine:
three of eight worlds pass the final same-geometry force balance; worlds 0, 1,
2, 3 and 7 remain above 2e-6 (maximum 3.5761e-6). An intermediate candidate run
passed five worlds with maximum 3.4978e-6. The captured contact sets, normals
and material values agree by pair, but atomic compaction order differs; these
counts are not a reliability estimate or a monotonic improvement claim.
All 10,463 active contacts still pass
independent geometry and all eight acceleration comparisons pass. No integration
or policy sample is admitted by these results.

Captured solver internals distinguish the remaining losses. Centering and
residual dot products match correctly rounded FP32 results, but discard final
low bits; the elliptic constitutive operator also subtracts nearly equal normal
and tangent terms in FP32. In the retained examples their combined generalized
force discrepancy reaches about 3.53e-6 in the final capture (3.88e-6 in the
intermediate capture). This is a concrete follow-up target for
low-lane propagation and cone arithmetic, not evidence for loosening tolerances
or increasing iteration counts. Historical failures and counterexamples remain.

This is an experimental component fix, not a training release, an NVRTC crash
root-cause fix, a full binary64 implementation or a 32/256-world qualification.
