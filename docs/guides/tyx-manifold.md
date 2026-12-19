# M16 device manifold and elliptic row assembly

`MeshContactWorkspace` connects `MeshQueryResult` to the existing
`EllipticDynamicsWorkspace` through scoped device buffers. It generates contact
positions/frames, relative COM Jacobians, material mixing, impedance, reference
acceleration and elliptic friction parameters. It retains the existing native
box-box multiple-point kernel; box/mesh and mesh/mesh use one witness midpoint.
The current explicit domain is implicit rigid box/mesh pairs, zero margin/gap,
condim3 elliptic contact, and default collision flags including MULTICCD off.
Other domains are rejected before allocation. This does not enable the full
original model compiler, integrator, rollout or training backend.

```python
contact_result = contacts.assemble_device(query_result, motion)
with contact_result.device_view() as rows:
    # Supply the original resident M/smooth/scalar constraint inputs as well.
    acceleration = dynamics.solve_device({**mechanics, **{k: rows[k] for k in (
        "counts", "jac", "aref", "D", "friction", "mu", "eligible"
    )}})
```

`motion` contains same-epoch `com`, `body_jac` (linear then angular COM rows),
and `qvel`. The caller owns these buffers until synchronous assembly returns.
Geometry views now expose the pose buffers that produced the query. They are
read-only loans, not copies; external owners must not mutate them while used.
Each result expires on the next attempt or close. Outstanding loans block
overwrite/close; overflow, invalid motion and invalid geometry cannot be loaned
to the solver. Full host downloads are explicit diagnostic operations. Small
query count/status and contact world-status readbacks remain.
