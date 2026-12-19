# Experimental M16 TYX mesh geometry queries

This opt-in implementation runs mesh vertex transformation, broad-phase
compaction and convex GJK/EPA queries on TYX CUDA. It is a geometry development
interface, **not a contact response, dynamics or learning backend**. Existing
MuJoCo-TYX dynamics admission and the original simulator remain unchanged.

## Interface and ownership

```python
from phymeo.backends.mujoco_tyx._mesh_catalog import compile_mesh_query_catalog
from phymeo.backends.mujoco_tyx._mesh_query import MeshQueryWorkspace

catalog = compile_mesh_query_catalog(mujoco, model)
with MeshQueryWorkspace(
    catalog, worlds=8, capacity=16384, tile=4096,
    cache_root=task_cache_directory,
) as query:
    # TYX CUDA FP32 arrays on device 0, shapes [W,G,3] and [W,G,3,3].
    # Synchronize an external producer before entry and retain its buffers.
    loan = query.query_device(device_positions, device_rotations)
    # Optional detached host download for diagnostics, not a simulation step:
    diagnostics = loan.read()
```

The catalog owns immutable copies of the compiled box/mesh support vertices,
original geometry/body IDs, implicit collision filters and margins. It does not
simplify the source hulls. An explicit geometry subset is a diagnostic selection,
not full-scene qualification. Unsupported geometry types, explicit pairs and
non-default collision flags are rejected.

Static vertices and reusable output/scratch arrays remain resident. The device
entry borrows poses without uploading them. The `query()` convenience entry
uploads host poses explicitly. A `(worlds + 1)` int32 count/error vector is still
read back to schedule bounded narrow-phase tiles, and each query synchronizes
before returning. This is not yet a fully asynchronous device simulation loop.
The current private result exposes host diagnostics; a stable device contact
consumer contract is still needed before force assembly.

A result loan expires on the next query attempt, including a failed attempt, or
workspace close. A downloaded result owns its read-only arrays. Candidate order
is unspecified; consumers must use world/geometry IDs. Capacity exhaustion raises
instead of silently dropping pairs. The workspace checks its computed allocation
against an explicit memory budget (256 MiB by default). This bounds owned arrays,
not the entire process, CUDA runtime or JIT cache. `tile=128` remains the default;
4096 is an explicit batching choice, not a new physics parameter.

Each pair is translated and scaled into local coordinates before the existing
generic GJK/EPA kernel runs. Outputs are transformed back into metres and world
coordinates; original support vertex IDs are preserved. This prevents the
generic kernel's unit-scale numerical floor from dominating micron-scale gaps.
The generic kernel itself and its iteration budgets are unchanged. UNKNOWN and
RESOURCE outcomes remain explicit. Even RESOLVED is the kernel's outcome, **not
an independent certificate of the requested physical accuracy**.
