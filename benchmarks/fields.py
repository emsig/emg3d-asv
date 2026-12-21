"""Benchmarks for emg3d.fields: source fields, receivers, magnetic field."""
import numpy as np

import emg3d

from ._common import (
    FREQUENCY,
    HAS_RECEIVER_METHOD,
    KERNEL,
    SUITE_VERSION,
    grid_and_model,
    receiver_coordinates,
)

SOURCES = {
    'dipole': lambda: emg3d.TxElectricDipole((0, 0, 50, 0, 0)),
    'finite': lambda: emg3d.TxElectricDipole((-100, 100, 0, 0, 50, 50)),
    'wire': lambda: emg3d.TxElectricWire(
        [[-500, -500, 50], [500, -500, 50], [500, 500, 50], [-500, 500, 50],
         [-500, -500, 50]]),  # closed: last point = first point
    'magnetic': lambda: emg3d.TxMagneticDipole((0, 0, 50, 0, 90)),
}


class _Fields:
    """Shared cache of the field benchmarks.

    64^3 grid and model; electric field with seeded random values (the run
    time of receiver interpolation and curl does not depend on the values,
    so no solve is needed); receiver coordinates; sources. Computed once in
    `setup_cache`, so asv can time several calls per sample. No `setup` in
    the benchmarks: with any `setup`, asv_runner (0.3.2) sets `number = 1`
    and re-runs setup before every call (asv#966).
    """
    version = SUITE_VERSION

    def setup_cache(self):
        grid, model = grid_and_model(KERNEL)
        rng = np.random.default_rng(42)
        data = (rng.standard_normal(grid.n_edges) +
                1j*rng.standard_normal(grid.n_edges))
        efield = emg3d.Field(grid, data, frequency=FREQUENCY)
        return {'grid': grid, 'model': model, 'efield': efield,
                'coords': receiver_coordinates(1000),
                'sources': {k: v() for k, v in SOURCES.items()}}


class SourceField(_Fields):
    """Source field on the 64^3 grid.

    Sources: point dipole, finite dipole (200 m), closed square wire loop
    (1 x 1 km), vertical magnetic dipole.
    """
    params = list(SOURCES)
    param_names = ['source']

    def time_source_field(self, c, source):
        emg3d.fields.get_source_field(c['grid'], c['sources'][source],
                                      FREQUENCY)


class Receiver(_Fields):
    """Field at 1000 receivers (64^3 grid); linear and cubic interpolation.

    Before v1.1 only cubic (no `method`); linear is skipped there.
    """
    params = ['linear', 'cubic']
    param_names = ['method']

    if not HAS_RECEIVER_METHOD:
        def setup(self, c, method):
            if method == 'linear':
                raise NotImplementedError

    def time_receiver(self, c, method):
        opts = {'method': method} if HAS_RECEIVER_METHOD else {}
        emg3d.fields.get_receiver(c['efield'], c['coords'], **opts)


class MagneticField(_Fields):
    """Magnetic field from the electric field (curl) on the 64^3 grid."""

    def time_magnetic_field(self, c):
        emg3d.get_magnetic_field(c['model'], c['efield'])
