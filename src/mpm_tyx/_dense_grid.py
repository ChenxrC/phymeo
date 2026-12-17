"""Reusable Cartesian storage for a dense single-world MPM solve."""

from copy import copy
from dataclasses import replace

from tyx.fem import BufferedGrid3D


class DenseGridReplay:
    def __init__(self):
        self.grid = self.previous = None
        self.active_capacity = 0

    def prepare(self, solver, positions, discard_graphs=None):
        # Use the eager solver's physical grid and occupancy. Spare slots are
        # allocation capacity only. They must never clamp a particle or omit a cell.
        model = solver.model
        grid = solver._allocate_grid(positions, model.particle_flags, solver._mpm_model.voxel_size,
                                     solver.temporary_store, solver.grid_padding)
        # All active cells are a subset of this logical box. Only count
        # them on the GPU when the box itself cannot prove they fit.
        occupancy = grid.cell_count()
        if occupancy > self.active_capacity:
            partition = solver._create_geometry_partition(grid, positions, model.particle_flags, -1)
            occupancy = partition.cell_count()
        old = self.grid
        resize = (old is None or occupancy > self.active_capacity
                  or any(n > cap for n, cap in zip(grid.res, old.res, strict=True)))
        if resize:
            if discard_graphs is not None:
                discard_graphs()
            old_res = old.res if old is not None else (0, 0, 0)
            capacity = tuple(cap if n <= cap else n + n // 2 + 8
                             for n, cap in zip(grid.res, old_res, strict=True))
            previous = old.logical_grid if old is not None else grid
            self.previous = BufferedGrid3D(capacity, previous, model.device)
            self.grid = BufferedGrid3D(capacity, grid, model.device)
            self.active_capacity = max(self.active_capacity, occupancy + max(8, occupancy // 4))
            solver.max_active_cell_count = self.active_capacity
            if old is not None:
                # Collision impulses use last step's global node ordering, even
                # with stress warmstarting off. Preserve that prefix on growth.
                last = solver._last_step_data
                history = last.ws_impulse_field
                logical_basis = replace(history.space.basis, geometry=previous)
                size = logical_basis.node_count()
                space = replace(history.space, basis=replace(history.space.basis, geometry=self.grid))
                grown = space.make_field(device=model.device)
                grown.dof_values[:size].assign(history.dof_values[:size])
                last.ws_impulse_field = grown
                last.ws_stress_field = None
                solver._scratchpad = None
        else:
            self.previous.update(old.logical_grid)
            self.grid.update(grid)

    def previous_impulse(self, field):
        # Scatter writes raw node values in the current layout. Sampling them
        # next frame requires the metric that was active at the time of writing.
        view = copy(field)
        view.space = replace(field.space, basis=replace(field.space.basis, geometry=self.previous))
        return view
