"""Memory: peak of the allocations of the work, traced with tracemalloc.

Not the peak memory of the process (asv `peakmem_`): that is dominated by
the imports (~150-200 MB), varies between runs and with the numba cache,
and hides changes of the work itself. tracemalloc counts the allocations
made while the work runs (NumPy arrays, also those allocated inside numba
functions), in bytes; nearly deterministic (a few kB between runs). Not
traced: plain-malloc allocations of C/Fortran libraries (BLAS, ...),
negligible for emg3d.
"""
import emg3d

from ._common import (
    SOLVE,
    SUITE_VERSION,
    compute_observed,
    grid_and_model,
    reset_gradient,
    simulation,
    source_field,
    traced_peak,
)


class _Memory:
    unit = 'bytes'
    version = SUITE_VERSION


class MemorySolve(_Memory):

    def track_solve(self):
        """Default solve on the 24^3 grid."""
        grid, model = grid_and_model(SOLVE)
        sfield = source_field(grid)
        return traced_peak(lambda: emg3d.solve(model, sfield, verb=0))


class MemorySimulation(_Memory):

    def track_compute(self):
        """Simulation: forward fields and responses (all sources)."""
        sim = simulation()

        def work():
            sim.clean('computed')
            sim.compute()

        return traced_peak(work)

    def track_gradient(self):
        """Simulation: gradient (back-propagation and assembly)."""
        sim = simulation()
        compute_observed(sim)
        _ = sim.misfit

        def work():
            reset_gradient(sim)
            _ = sim.gradient

        return traced_peak(work)
