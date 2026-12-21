"""Benchmarks for emg3d.solver: multigrid kernels and full solves."""
import emg3d

from ._common import KERNEL, SOLVE, SUITE_VERSION, grid_and_model, source_field


class _Kernels:
    """Shared cache of the kernel benchmarks (64^3 grid).

    Volume model, source field, zero field, residual, and coarse fields; in
    `setup_cache` (computed once, not before every call, as `setup` would
    be), so asv can time several calls per sample. The kernels change
    `efield` in place, but not the work they do.
    """
    version = SUITE_VERSION

    def setup_cache(self):
        return _kernel_cache()


def _kernel_cache():
    grid, model = grid_and_model(KERNEL)
    sfield = source_field(grid)
    vmodel = emg3d.models.VolumeModel(model, sfield)
    efield = emg3d.Field(grid, frequency=sfield.frequency)
    residual = emg3d.solver.residual(vmodel, sfield, efield)
    cefields = {sc: emg3d.solver.restriction(vmodel, sfield, residual, sc)[2]
                for sc in (0, 1)}
    return {'vmodel': vmodel, 'sfield': sfield, 'efield': efield,
            'residual': residual, 'cefields': cefields}


class Residual(_Kernels):
    """Residual on the 64^3 grid."""

    def time_residual(self, c):
        emg3d.solver.residual(c['vmodel'], c['sfield'], c['efield'])


class Smoothing(_Kernels):
    """One Gauss-Seidel sweep on the 64^3 grid; lr_dir: line relaxation."""
    params = [0, 1, 2, 3]
    param_names = ['lr_dir']

    def time_smoothing(self, c, lr_dir):
        emg3d.solver.smoothing(c['vmodel'], c['sfield'], c['efield'], 1,
                               lr_dir)


class RestrictionProlongation(_Kernels):
    """Restriction and prolongation on the 64^3 grid; sc_dir: semicoarsening."""
    params = [0, 1]
    param_names = ['sc_dir']

    def time_restriction(self, c, sc_dir):
        emg3d.solver.restriction(c['vmodel'], c['sfield'], c['residual'],
                                 sc_dir)

    def time_prolongation(self, c, sc_dir):
        emg3d.solver.prolongation(c['efield'], c['cefields'][sc_dir], sc_dir)


# Solver options per case. maxit=100 for plain multigrid (needs ~33 cycles),
# so a slower convergence still shows in the time instead of hitting maxit.
# No VTI or triaxial model: the kernels always use eta_x/y/z, so isotropic,
# VTI and triaxial models are the same work (same time and iterations; the
# triaxial gradient is in simulations.py).
SOLVER_CASES = {
    'mg': {'sslsolver': False, 'semicoarsening': False,
           'linerelaxation': False, 'maxit': 100},
    'bicgstab': {'sslsolver': True, 'semicoarsening': False,
                 'linerelaxation': False},
    'default': {},  # BiCGSTAB, MG with semicoarsening and line relaxation
}


def _solve_inputs(case):
    grid, model = grid_and_model(SOLVE)
    return model, source_field(grid), {'verb': 0, **SOLVER_CASES[case]}


class Solve:
    """Full solve to tol=1e-6 on the 24^3 grid.

    Cases: plain multigrid; BiCGSTAB preconditioned with it; the default
    (BiCGSTAB, semicoarsening, line relaxation).
    The time includes the number of iterations (see SolveIterations).
    """
    version = SUITE_VERSION
    params = list(SOLVER_CASES)
    param_names = ['case']
    number = 1
    repeat = (1, 3, 5.0)

    def setup(self, case):
        self.model, self.sfield, self.opts = _solve_inputs(case)

    def time_solve(self, case):
        emg3d.solve(self.model, self.sfield, **self.opts)


class SolveIterations:
    """Iterations of the solves above (separates convergence from speed).

    it_mg: multigrid cycles; it_ssl: BiCGSTAB iterations (0 without).
    """
    version = SUITE_VERSION
    params = list(SOLVER_CASES)
    param_names = ['case']
    unit = 'iterations'

    def setup_cache(self):
        out = {}
        for case in SOLVER_CASES:
            model, sfield, opts = _solve_inputs(case)
            _, info = emg3d.solve(model, sfield, return_info=True, **opts)
            out[case] = (info['it_mg'], info['it_ssl'])
        return out

    def track_it_mg(self, iterations, case):
        return iterations[case][0]

    def track_it_ssl(self, iterations, case):
        return iterations[case][1]
