"""Benchmarks for emg3d.Simulation: forward, gradient, J v, and the parts of
the gradient outside the solver.

24^3 grid (model grid = computational grid, see _common.simulation); two
sources, one frequency, 20 electric receivers; one worker. Observed data
from the same model with seeded noise, so the residual is not zero (else the
adjoint solves end at once). `jtvec` is not benchmarked: it sets the
residual and returns `gradient` (the same work).

`compute`, `gradient` and `jvec` are dominated by the solver (~99 %). The
rest of the gradient is timed on its own: its assembly from the forward and
back-propagated fields (GradientAssembly), and the adjoint source of many
receivers (AdjointSource).
"""
import numpy as np

import emg3d

from ._common import (
    FREQUENCY,
    HAS_JVEC,
    HAS_RECEIVER_INTERPOLATION,
    HAS_TRIAXIAL_GRADIENT,
    KERNEL,
    SUITE_VERSION,
    compute_observed,
    grid_and_model,
    receiver_coordinates,
    reset_gradient,
    simulation,
)


class _Simulation:
    """Shared cache: isotropic and triaxial simulations with fields,
    observed data, misfit, and gradient (back-propagated fields).

    Each benchmark runs in its own process with a fresh copy of the cache.
    """
    version = SUITE_VERSION

    def setup_cache(self):
        sims = {}
        for anisotropy in ['iso', 'tri']:
            sim = simulation(anisotropy)
            compute_observed(sim)
            _ = sim.misfit  # residual and weights
            if anisotropy == 'iso' or HAS_TRIAXIAL_GRADIENT:
                _ = sim.gradient  # back-propagated fields
            sims[anisotropy] = sim
        return sims


class _Solves(_Simulation):
    """With `setup` (to reset the simulation): one call per sample."""
    number = 1
    repeat = (1, 3, 10.0)


class SimulationCompute(_Solves):
    """Forward fields and responses for all sources."""

    def setup(self, sims):
        self.sim = sims['iso']
        self.sim.clean('computed')

    def time_compute(self, sims):
        self.sim.compute()


class SimulationGradient(_Solves):
    """Adjoint-state gradient (back-propagation for all sources)."""

    def setup(self, sims):
        self.sim = sims['iso']
        reset_gradient(self.sim)

    def time_gradient(self, sims):
        _ = self.sim.gradient


class SimulationGradientTriaxial(_Solves):
    """As SimulationGradient, triaxial model (three gradients; from v1.6)."""

    def setup(self, sims):
        if not HAS_TRIAXIAL_GRADIENT:
            raise NotImplementedError
        self.sim = sims['tri']
        reset_gradient(self.sim)

    def time_gradient(self, sims):
        _ = self.sim.gradient


class SimulationJvec(_Solves):
    """Sensitivity times a model vector (see _common.HAS_JVEC)."""

    def setup(self, sims):
        if not HAS_JVEC:
            raise NotImplementedError
        self.sim = sims['iso']
        self.vector = np.ones(self.sim.model.shape)

    def time_jvec(self, sims):
        self.sim.jvec(self.vector)


def _no_bcompute():
    """Replaces Simulation._bcompute: keep the back-propagated fields."""


def _assemble_gradient(sim):
    """Gradient from the stored forward and back-propagated fields.

    `gradient` always back-propagates first (`_bcompute`); that is replaced
    by a no-op on the instance, so only the assembly is timed: products of
    the fields, mapping to cell centres, derivative chain of the mapping.
    """
    sim._bcompute = _no_bcompute
    sim._gradient = None
    _ = sim.gradient


class GradientAssembly(_Simulation):
    """Gradient assembly from stored fields (no solves), isotropic."""

    def time_gradient_assembly(self, sims):
        _assemble_gradient(sims['iso'])


class GradientAssemblyTriaxial(_Simulation):
    """As GradientAssembly, triaxial model (from v1.6)."""

    if not HAS_TRIAXIAL_GRADIENT:
        def setup(self, sims):
            raise NotImplementedError

    def time_gradient_assembly(self, sims):
        _assemble_gradient(sims['tri'])


class AdjointSource:
    """Adjoint source of the gradient (residual source field): one source,
    200 electric receivers, on the 64^3 grid.

    Residual and weights are set directly (seeded), no fields are computed.
    """
    version = SUITE_VERSION

    def setup_cache(self):
        _, model = grid_and_model(KERNEL)
        sources = emg3d.surveys.txrx_coordinates_to_dict(
                emg3d.TxElectricDipole, (0, 0, 50, 0, 0))
        receivers = emg3d.surveys.txrx_coordinates_to_dict(
                emg3d.RxElectricPoint, receiver_coordinates(200))
        survey = emg3d.Survey(sources, receivers, (FREQUENCY, ),
                              noise_floor=1e-15, relative_error=0.05)
        inp = {'survey': survey, 'model': model, 'max_workers': 1,
               'gridding': 'same', 'solver_opts': {'verb': 0}}
        if HAS_RECEIVER_INTERPOLATION:
            inp['receiver_interpolation'] = 'linear'
        sim = emg3d.Simulation(**inp)

        rng = np.random.default_rng(42)
        shape = sim.data.observed.shape
        data = 1e-12*(rng.standard_normal(shape) +
                      1j*rng.standard_normal(shape))
        sim.data['synthetic'] = sim.data.observed.copy(data=data)
        sim.data['residual'] = sim.data.observed.copy(data=0.1*data)
        sim.data['weights'] = sim.data.observed.copy(
                data=np.ones(shape, dtype=float))
        return sim

    def time_adjoint_source(self, sim):
        sim._get_rfield(*sim._srcfreq[0])
