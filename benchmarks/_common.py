"""Shared model, survey and helpers for the emg3d benchmarks.

The suite covers the current API, from emg3d v1.0.0 onwards. Differences
between versions are handled here, with feature checks, not version numbers.
"""
import importlib
import importlib.util
import inspect
import tracemalloc

import numpy as np

import emg3d

# Version of the suite's benchmarks, given to asv as `version` of every
# class. asv otherwise identifies a benchmark by the hash of its own code
# only, not of the helpers here: a change of the inputs (grids, model,
# survey) would mix new results into the old series. With it set, asv also
# ignores edits of the benchmarks' own code: bump it for any change of a
# benchmark or of its inputs.
SUITE_VERSION = '2.0'

# Grid sizes (cells per direction): `KERNEL` for single kernels (multigrid
# parts, fields, interpolation), `SOLVE` for full solves and simulations.
KERNEL = 64
SOLVE = 24

FREQUENCY = 1.0  # Hz

# Distance from the centre to the boundary in all directions (m). At 1 Hz:
# ~8 skin depths in the sediments (1 Ohm.m), ~14 in the sea water.
DISTANCE = 4000.0


def stretched_widths(n, width, distance=DISTANCE):
    """Cell widths: uniform core in the centre, stretched towards the sides.

    A third of the `n` cells (rounded to an even number of side cells) of
    `width` in the centre; the remaining cells grow geometrically on both
    sides to reach +/- `distance`. The factor is found by bisection, so the
    grid does not depend on the emg3d version (unlike construct_mesh). For
    n=24 (core 8): factor 1.33 for 100 m, 1.51 for 50 m.
    """
    core = n//3 + (n - n//3) % 2
    side = (n - core)//2
    rest = distance - core*width/2
    lo, hi = 1.0, 3.0
    for _ in range(60):
        factor = (lo + hi)/2
        if width*np.sum(factor**np.arange(1, side + 1)) > rest:
            hi = factor
        else:
            lo = factor
    outer = width*factor**np.arange(1, side + 1)
    return np.r_[outer[::-1], np.full(core, width), outer]


def stretched_grid(n, width_xy=100.0, width_z=50.0, distance=DISTANCE):
    """Stretched n x n x n grid centred on (0, 0, 0) (the seafloor)."""
    hxy = stretched_widths(n, width_xy, distance)
    hz = stretched_widths(n, width_z, distance)
    origin = (-hxy.sum()/2, -hxy.sum()/2, -hz.sum()/2)
    return emg3d.TensorMesh([hxy, hxy, hz], origin=origin)


def grid_and_model(n, anisotropy='iso'):
    """Deep-sea model on a stretched n x n x n grid.

    A workload model: realistic contrasts, stretching and boundary distance,
    but too coarse for accurate responses (see README).

    Sea water (0.3 Ohm.m) above the seafloor at z=0 (no air: deep sea),
    sediments (1 Ohm.m) below, and a resistive block (50 Ohm.m) of
    1 x 1 km, 500-700 m below the seafloor.

    anisotropy : 'iso', 'vti' (sediments: res_z = 2 res_x), or 'tri'
    (sediments: also res_y = 1.5 res_x).
    """
    grid = stretched_grid(n)

    xc, yc, zc = grid.cell_centers_x, grid.cell_centers_y, grid.cell_centers_z
    sediments = np.zeros(grid.shape_cells, dtype=bool)
    sediments[:, :, zc < 0] = True
    res = np.where(sediments, 1.0, 0.3)
    block = ((np.abs(xc)[:, None, None] < 500) &
             (np.abs(yc)[None, :, None] < 500) &
             ((zc < -500) & (zc > -700))[None, None, :])
    res[block] = 50.0

    inp = {'property_x': res, 'mapping': 'Resistivity'}
    if anisotropy in ['vti', 'tri']:
        inp['property_z'] = np.where(sediments, 2*res, res)
    if anisotropy == 'tri':
        inp['property_y'] = np.where(sediments, 1.5*res, res)

    return grid, emg3d.Model(grid, **inp)


def source():
    """Electric dipole source, x-directed, 50 m above the seafloor."""
    return emg3d.TxElectricDipole((0, 0, 50, 0, 0))


def source_field(grid):
    return emg3d.fields.get_source_field(grid, source(), FREQUENCY)


def receiver_coordinates(nrec):
    """`nrec` receivers on a diagonal line 1 m above the seafloor."""
    return (np.linspace(-2000, 2000, nrec), np.linspace(-1000, 1000, nrec),
            np.full(nrec, 1.0), np.full(nrec, 20.0), np.full(nrec, 5.0))


def survey():
    """Survey: two sources, 20 electric receivers, one frequency.

    Inline along x, 1 m above the seafloor. No magnetic receivers: their
    adjoint source needs discretize from v1.3 until #373 (v1.10.0), so the
    gradient would fail in those versions (no discretize in the
    environments); their forward parts (curl, receiver interpolation) are in
    fields.py.
    """
    sources = emg3d.surveys.txrx_coordinates_to_dict(
            emg3d.TxElectricDipole, ([-200, 200], 0, 50, 0, 0))
    receivers = emg3d.surveys.txrx_coordinates_to_dict(
            emg3d.RxElectricPoint, (np.linspace(-2000, 2000, 20), 0, 1, 0, 0))
    return emg3d.Survey(sources, receivers, (FREQUENCY, ),
                        noise_floor=1e-15, relative_error=0.05)


def simulation(anisotropy='iso'):
    """Simulation on the 24^3 grid (model grid = computational grid).

    One worker; linear receivers (from v1.1, the right choice for the
    adjoint-state gradient; v1.0 has only cubic).

    Not with a different model grid: the adjoint mapping back to it in the
    gradient needs discretize from #281 (v1.5) until #373 (v1.10.0), and
    without discretize it only warns from v1.6 on (gradient of zeros). The
    forward mapping is in models.InterpolateToGrid (volume), the
    adjoint one (emg3d's own, from v1.10.0) in models.InterpolateAdjoint.
    """
    _, model = grid_and_model(SOLVE, anisotropy)
    inp = {'survey': survey(), 'model': model, 'max_workers': 1,
           'gridding': 'same', 'solver_opts': {'verb': 0, 'tol': 1e-6}}
    if HAS_RECEIVER_INTERPOLATION:
        inp['receiver_interpolation'] = 'linear'
    return emg3d.Simulation(**inp)


def compute_observed(sim, seed=1234):
    """compute(observed=True) with reproducible noise.

    `observed=True` adds noise (as `noise_floor` and `relative_error` are
    set; from v1.2 through `add_noise=True`, the default; it is not passed
    explicitly, as v1.2 forwards it to `Survey.add_noise`, which fails).
    emg3d draws the noise with np.random.randn (v1.0-v1.1) or an unseeded
    np.random.default_rng() (v1.2+): seed both for the call, so the residual,
    and with it the adjoint solves, are the same in each run.
    """
    orig = np.random.default_rng
    np.random.seed(seed)
    np.random.default_rng = lambda *args, **kwargs: orig(seed)
    try:
        sim.compute(observed=True)
    finally:
        np.random.default_rng = orig


def reset_gradient(sim):
    """Remove the cached gradient and back-propagated fields.

    (`clean('gradient')` does that from v1.3, but not in v1.0-v1.2.)
    """
    for name in ['_dict_bfield', '_dict_bfield_info']:
        if hasattr(sim, name):
            delattr(sim, name)
    sim._gradient = None


def traced_peak(func):
    """Peak memory (bytes) traced by tracemalloc while running `func`.

    Counts the allocations of the work only (NumPy arrays, also inside numba
    functions), not the baseline of the imports; nearly deterministic.
    """
    func()  # warm-up (numba compilation, caches)
    tracemalloc.start()
    try:
        func()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


# Features that are not in all versions since v1.0.0 (checked in the code, so
# the same work is done in each version where the feature exists).
# - receiver_interpolation (v1.1): taken from **kwargs, not in the signature.
HAS_RECEIVER_INTERPOLATION = (
    'receiver_interpolation' in inspect.getsource(emg3d.Simulation.__init__))
# - method of get_receiver (v1.1).
HAS_RECEIVER_METHOD = (
    'method' in inspect.signature(emg3d.fields.get_receiver).parameters)
# - center_on_edge of construct_mesh (#275, v1.5); its default changed in
#   v1.10.0 (True -> False), so it is set explicitly where it exists.
HAS_CENTER_ON_EDGE = 'center_on_edge' in inspect.getsource(emg3d.meshes)
# - gradient for anisotropic models: from #283 (before v1.6); until then
#   it raises for `model.case != 'isotropic'` (v1.0: in emg3d.optimize).
def _gradient_source():
    src = inspect.getsource(emg3d.Simulation.gradient.fget)
    if importlib.util.find_spec('emg3d.optimize') is not None:
        optimize = importlib.import_module('emg3d.optimize')
        if hasattr(optimize, 'gradient'):
            src += inspect.getsource(optimize.gradient)
    return src


HAS_TRIAXIAL_GRADIENT = "case != 'isotropic'" not in _gradient_source()
# - adjoint of volume averaging without discretize: from #373 (v1.10.0).
HAS_VOLUME_ADJOINT = hasattr(emg3d.maps, '_interp_volume_average_adj_kernel')
# - jvec: from v1.3, but until #373 (in v1.10.0) it needs discretize (not in
#   the environments); without it, it only warns and returns None.
HAS_JVEC = hasattr(emg3d.Simulation, 'jvec') and (
    importlib.util.find_spec('discretize') is not None or
    'get_edge_inner_product_deriv' not in inspect.getsource(emg3d.simulations)
)
