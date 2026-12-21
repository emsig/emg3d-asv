"""Benchmarks for emg3d.models and emg3d.maps (model interpolation)."""
import numpy as np

import emg3d

from ._common import (
    DISTANCE,
    HAS_VOLUME_ADJOINT,
    KERNEL,
    SUITE_VERSION,
    grid_and_model,
    stretched_grid,
)


class _Grids:
    """Shared cache: model on the stretched 64^3 grid, and a second stretched
    64^3 grid (other cell widths and extent). In `setup_cache`, so asv can
    time several calls per sample."""
    version = SUITE_VERSION

    def setup_cache(self):
        grid, model = grid_and_model(KERNEL)
        return model, stretched_grid(KERNEL, 95.0, 47.0, DISTANCE - 300)


class InterpolateToGrid(_Grids):
    """Model interpolation from one 64^3 grid to the other one.

    Methods: volume averaging (also the forward mapping from the model grid
    to the computational grid in a Simulation), linear, cubic.
    """
    params = ['volume', 'linear', 'cubic']
    param_names = ['method']

    def time_interpolate_to_grid(self, c, method):
        model, grid = c
        model.interpolate_to_grid(grid, method=method)


class InterpolateAdjoint:
    """Adjoint of volume averaging, (3, 64^3) values back to the model grid.

    As used in the gradient of a Simulation whose model grid differs from
    the computational grid. Without discretize only from #373 (v1.10.0);
    skipped before. Adds in place to `out` (same work in each call).
    """
    version = SUITE_VERSION

    if not HAS_VOLUME_ADJOINT:
        def setup(self, c):
            raise NotImplementedError

    def setup_cache(self):
        grid, _ = grid_and_model(KERNEL)
        ngrid = stretched_grid(KERNEL, 95.0, 47.0, DISTANCE - 300)
        rng = np.random.default_rng(42)
        values = rng.standard_normal((3, *ngrid.shape_cells))
        out = np.zeros((3, *grid.shape_cells))
        return grid, ngrid, values, out

    def time_interpolate_adjoint(self, c):
        grid, ngrid, values, out = c
        emg3d.maps._interp_volume_average_adj(out, grid, values, ngrid)
