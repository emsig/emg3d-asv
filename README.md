# Benchmarks for emg3d using airspeed velocity

[![asv](https://img.shields.io/badge/benchmarked%20by-asv-blue.svg?style=flat)](https://emsig.xyz/emg3d-asv)

The benchmarks cover the computationally expensive parts of emg3d, for the
current API (from v1.0.0), in run time and memory:

| Module           | Benchmarks                                              |
|------------------|---------------------------------------------------------|
| `solver.py`      | residual, smoothing (line relaxation 0-3), restriction and prolongation (semicoarsening 0, 1) on 64³; full solves on 24³ (multigrid, BiCGSTAB, default) and their iteration counts |
| `fields.py`      | source fields (dipole, finite dipole, closed wire loop, magnetic dipole), receiver interpolation (linear, cubic; 1000 receivers), magnetic field; on 64³ |
| `meshes.py`      | `construct_mesh` for a deep-sea survey                   |
| `models.py`      | `Model.interpolate_to_grid` (volume, linear, cubic) and the adjoint of volume averaging, on 64³ |
| `simulations.py` | `Simulation` on 24³ (two sources, 20 receivers): `gradient`, `jvec`; the parts of the gradient outside the solver: assembly from the fields (isotropic, triaxial), adjoint source (200 receivers, 64³) |
| `memory.py`      | memory of the work (tracemalloc peak) of a solve, and of `compute` and `gradient` of a simulation, on 24³ |

The model is a deep-sea case (sea water above the seafloor, no air;
sediments, a resistive block) at 1 Hz, on stretched grids (uniform core,
geometric stretching to ±4 km; on 24³ by factors 1.33 horizontally and 1.51
vertically, which makes the multigrid work: plain multigrid needs ~33
cycles). The grids are built in the suite, not with `construct_mesh`, so
they are the same for all versions.

The 24³ grid is a workload grid, not an accurate one: contrasts, stretching
and the distance to the boundary are realistic (the boundary at 4 km changes
the responses by less than 2 %, checked on 64³), but its core cells are too
coarse and too few for accurate responses (inline Ex off by up to 40 %
against empymod; accurate to a few percent needs ~48³ with a core of
50/25 m, about 8 times more expensive). The benchmarks measure run time and
memory; accuracy is tested in emg3d itself. (Figures checked with emg3d
v1.10 against empymod, with `scripts/emg3d_mesh_convergence.py` of the
maintainer's notes; they are not part of this repo.)

How it is measured:

- All inputs are deterministic (the noise of the observed data is seeded;
  v1.0-v1.1 draw it with another generator than later versions, so the
  observed data differ there, but not the work: same iteration counts).
- Each benchmark does the same work in every version; differences between
  versions are handled with feature checks in `benchmarks/_common.py`.
  Benchmarks of features that a version lacks are skipped: linear receivers
  before v1.1; the triaxial gradient assembly before v1.6 (#283); `jvec` before
  v1.10.0 (#373; before, it needs discretize, which is not in the
  environments); the adjoint of volume averaging before v1.10.0 (same
  reason).
- No VTI or triaxial solves: the solver kernels always use the conductivities
  in x, y and z, so they take the same time and iterations as isotropic
  ones. Anisotropy adds work only in the gradient (one per direction).
- `gradient` and `jvec` are dominated by the solver (~99 %); they stay as
  end-to-end benchmarks, and the rest of the gradient is benchmarked on its
  own (assembly, adjoint source). `compute` and the triaxial gradient are
  not benchmarked: over all commits they moved only with the solver. (They
  were in the first full run of this suite; their results stay in
  `emg3d-bench`, but are not shown on the website.)
- Fast benchmarks take their inputs from `setup_cache` and have no `setup`:
  with a `setup`, asv_runner (0.3.2, pinned) times only one call per sample
  and re-runs `setup` before each call.
- Memory is the peak of the allocations of the work (tracemalloc; NumPy
  arrays, also those allocated inside numba functions; not plain-malloc
  allocations of C/Fortran libraries), not the peak memory of the process,
  which is dominated by the imports (~150-200 MB). It varies by a few kB
  between runs.
- `SUITE_VERSION` in `benchmarks/_common.py` is the `version` of every
  benchmark: asv otherwise identifies a benchmark by its own code only, not
  by the inputs built in `_common.py`. With it set, asv also ignores edits
  of the benchmarks' own code: bump it for any change of a benchmark or of
  its inputs; asv then starts new series.
- Not covered: a model grid that differs from the computational grid in a
  `Simulation` (its gradient needs discretize from v1.5 until v1.10.0;
  the forward and adjoint mappings are benchmarked on their own), magnetic
  receivers in a `Simulation` (same reason; curl and receiver interpolation
  are benchmarked on their own), several frequencies, several workers,
  `layered=True`, file I/O, time domain.

Single benchmarks take milliseconds to a second, a full run about 100 s per
commit. Before improving the speed or memory of a function, write a
benchmark for it.

The first suite (2019-2021; solver, smoothing and residual, from the
first commit) is in the tag `suite-v1`, its results in `emg3d-bench`
(`suite-v1/`), and its graphs on
[emsig.xyz/emg3d-asv/v1](https://emsig.xyz/emg3d-asv/v1/).

To look at a grid and model with sources and receivers (interactive 3D
slicer; needs [uv](https://docs.astral.sh/uv); it installs emg3d,
discretize, matplotlib, and xarray for the script; emg3d is the latest
release, not a benchmarked commit, which does not matter for the geometry):

```
uv run plot_model.py               # 24³: solves and simulations
uv run plot_model.py --zoom 1500   # only ±1.5 km, to see the core cells
uv run plot_model.py --size 64     # 64³: kernels and fields
uv run plot_model.py --aniso vti   # vertical resistivity (VTI)
```

Old versions of emg3d do not run with NumPy 2, so there are two environments
(see `asv.conf.json`):

| Python | NumPy  | SciPy  | numba  | Commits         |
|--------|--------|--------|--------|-----------------|
| 3.12   | 1.26.4 | 1.13.1 | 0.60.0 | v1.0.0 – v1.9.1 |
| 3.14   | 2.5.5  | 1.18.1 | 0.68.1 | v1.8.7 – main   |

The overlap allows to compare the environments. Each environment is a
separate series in the graphs.

## Setup

- conda (e.g. miniforge) for the environments, and asv (tested with 0.6.6;
  e.g. `uvx asv`).
- This repo and `emg3d-bench` side by side (the results go to
  `../emg3d-bench/results`).
- Network access: asv clones emg3d from GitHub, and pip fetches the build
  requirements of each commit from PyPI.
- `asv machine --yes` once per machine. Each machine is a separate series in
  the graphs; timings are only comparable within a machine.
- All packages are pinned (`asv.conf.json`), so an environment created on
  another machine or later has the same versions. Update them on purpose;
  then run all commits of that environment again.
- Tested on macOS (arm64); meant to run on Linux (x86_64) as well. Windows
  is not tested.

## Running

asv runs the first-parent commits of `main`:

```
asv run -E conda:3.12 v1.0.0~1..v1.9.1  # v1.0.0 - v1.9.1
asv run -E conda:3.14 v1.8.6..main      # v1.8.7 - main
./publish.sh
asv preview               # check it
git push origin gh-pages
```

For new commits later, add `--skip-existing-commits` to the last run.
`asv.conf.json` sets the threading variables to 1 in the benchmark
environments, as outlined in the
[asv-docs](https://asv.readthedocs.io/en/stable/tuning.html#library-settings).
The results are written to `../emg3d-bench/results` (commit and push them
there). `publish.sh` builds the website in the `gh-pages` branch of this repo,
including the pages of the first suite (`v1/`). Do not use `asv gh-pages`
directly: it replaces the whole website, and `v1/` would be lost.

The results which are shown on
[emsig.xyz/emg3d-asv](https://emsig.xyz/emg3d-asv) are stored in the
[github.com/emsig/emg3d-bench](https://github.com/emsig/emg3d-bench)-repo.
