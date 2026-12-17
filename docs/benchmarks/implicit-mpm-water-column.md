# Implicit MPM closed water column

This test measures numerical settlement of a resting column. No surface extraction, position
clamping in the example, or volume recovery is applied. The solver's own collider projection
is enabled. The comparison uses Newton 1.9.0 as an independent reference. The runtime and
the regression test use TYX and require neither Newton nor Warp.

## Reproduction

Run `python -m pytest -q tests/sim_v1/test_mpm_water_column.py` with TYX CUDA.
The initial block is 0.36 × 0.48 × 0.48 m. Use a 36 × 48 × 48 lattice with 10 mm spacing,
seed 42 and independent uniform jitter of ±4 mm. Each sample has mass 0.001 kg and radius
0.005 m. The test defines the exact axis conversion, wall half sizes and gate position.

For the Newton reference start with the v1.9.0 `example_mpm_water_dam_break.py` solver.
Use the same FP32 positions, masses and radii, zero velocities, and unit initial plastic
volume ratios. Replace the example's hollow tank with the same five box meshes and floor.
Use only `step` and `project_outside` with a 0.0003 m projection threshold. Omit the example's
additional tank clipping kernel. The reference uses fixed meshes, while the PHYMEO gate is
a prescribed boundary held stationary. At intersecting walls, the closest face can differ.

Both runs use a dense 0.03 m grid, PIC transfer, Q1 velocities, P0 strain, S2 contact,
gravity 9.81 m/s², dt 0.003 s, one substep, GS, tolerance 1e-6, and 500 steps. Set friction,
yield stress and tensile ratio to zero, viscosity to 0.001, Young's modulus and yield pressure
to 1e15, and Poisson's ratio to 0.3. Change only the listed iteration budget or stress warm start.

## Observed results on RTX 5060 Laptop

Initial center of mass was 240.00 mm. Heights below are in mm, pressure in Pa. Mean pressure
is the particle average of one third of the stress trace, positive in compression.

| Stress warm start | Iterations | Newton mean height | PHYMEO mean height | Newton top | PHYMEO top | Newton pressure | PHYMEO pressure |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 50 | 209.51 | 209.33 | 435.87 | 435.48 | 2052.73 | 2050.41 |
| none | 200 | 231.27 | 232.60 | 467.87 | 469.32 | 2271.25 | 2284.31 |
| none | 500 | 232.00 | 233.52 | 469.18 | 471.14 | 2274.88 | 2298.11 |
| particles | 50 | 231.94 | 233.50 | 469.19 | 471.07 | 2279.14 | 2289.66 |

The original no-warm-start run at 50 iterations ended at 126.29 mm mean height and
302.20 mm top. The initial grid quantities agreed to about 1e-7 relative L2. On the first
contact sweep the grid impulse norms matched. The strain map already doubles its argument
to account for the symmetric tensor inner product. A second factor of one half in the
transpose therefore applied only half the stress correction to the grid velocity.

After correcting the adjoint, scaling regularization by 0.01 dt²/(ρ_max dx²) and bounding
the omitted normal/shear coupling, plain GS ended at 175.07 mm versus 175.04 mm with
Newton acceleration disabled. Restarted extrapolation of stress, velocity and impulse
closed the remaining solver gap. With 50 iterations and no stress warm start the largest
per-step difference in mean height over the full run was 0.194 mm. Eager and dense replay
produced identical per-step summary measurements in both 50-iteration configurations.

Particle count, maximum height and plastic volume ratio alone do not establish volume
conservation. With particle warm start the center still drops by 6.50 mm in 1.5 seconds.
The regression checks agreement to half a particle spacing and guards against pressure loss.
It does not certify long-term incompressibility or pointwise equality of wall pressure.
