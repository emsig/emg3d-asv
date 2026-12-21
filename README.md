# Benchmarks for emg3d using airspeed velocity

[![asv](https://img.shields.io/badge/benchmarked%20by-asv-blue.svg?style=flat)](https://emsig.xyz/emg3d-asv)

Currently there are benchmarks for `solver`, `smoothing`, and `residual`
(`emg3d.solver`), for time (`time.py`) and peak memory (`memory.py`).

Not too many benchmarks so far. But enough to detect any severe regression.
More importantly, everything is set up and in place. So before trying to
improve speed or memory in any function, write a benchmark for it.

The benchmarks run for all commits of emg3d (except the initial one, which
has no code). Old versions of emg3d do not run with NumPy 2, so there are two
environments (see `asv.conf.json`):

| Python | NumPy  | Commits            |
|--------|--------|--------------------|
| 3.12   | 1.26   | first – v1.9.1     |
| 3.14   | latest | v1.8.4 – main      |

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
- The newest environment takes the latest versions when it is created; on
  another machine (or later) these differ. The older environments are
  pinned to the tested versions.
- Tested on macOS (arm64) only; Linux should work as is, Windows is not
  tested.

## Running

asv runs the first-parent commits of `main`:

```
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
asv run -E conda:3.12 72f12ab..v1.9.1   # after the initial commit - v1.9.1
asv run -E conda:3.14 v1.8.3..main      # v1.8.4 - main
asv publish
asv gh-pages
```

For new commits later, add `--skip-existing-commits` to the last run. The
threading variables are set as outlined in the
[asv-docs](https://asv.readthedocs.io/en/stable/tuning.html#library-settings).
The results are written to `../emg3d-bench/results` (commit and push them
there); `asv gh-pages` pushes the html to the `gh-pages` branch of this repo.

The results which are shown on
[emsig.xyz/emg3d-asv](https://emsig.xyz/emg3d-asv) are stored in the
[github.com/emsig/emg3d-bench](https://github.com/emsig/emg3d-bench)-repo.
