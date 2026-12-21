# /// script
# requires-python = ">=3.12"
# dependencies = ["emg3d", "discretize", "matplotlib", "numpy", "xarray"]
# ///
"""Interactive 3D slicer of a grid and model of the benchmarks.

Grid, model, sources and receivers come from `benchmarks/`, so the figure
shows exactly what is benchmarked: log10 resistivity with the cell edges
drawn (core and stretching are visible), and the sources and receivers
projected onto the three slices. Click or scroll in the panels to move the
slices.

    uv run plot_model.py               # 24^3: solves and simulations
    uv run plot_model.py --size 64     # 64^3: kernels, fields
    uv run plot_model.py --aniso vti   # res_z (VTI) instead of res_x
    uv run plot_model.py --zoom 1500   # only +/-1500 m (the core)

At full extent the 50 m core cells in z show as a dark band; zoom in for
them. The 64^3 grid has many cells; the cell edges then hide much of the
colours.
"""
import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from benchmarks import _common as c
from benchmarks import fields as f


def electrodes(n):
    """(label, points (npts, 3), style) of the sources and receivers."""
    out = []
    if n == c.KERNEL:  # Field benchmarks.
        for i, (name, src) in enumerate(f.SOURCES.items()):
            pts = np.atleast_2d(src().points)
            out.append((f'source: {name}', pts,
                        {'marker': 'o', 'ms': 4, 'c': f'C{i}'}))
        x, y, z = c.receiver_coordinates(1000)[:3]
        out.append(('1000 receivers', np.c_[x, y, z],
                    {'ls': '-', 'lw': 2, 'c': 'C7'}))
    else:  # Solves and simulations.
        out.append(('source (solves)', np.atleast_2d(c.source().center),
                    {'marker': '*', 'ms': 14, 'c': 'k', 'ls': ''}))
        srvy = c.survey()
        src = np.array([s.center for s in srvy.sources.values()])
        rec = np.array([r.center for r in srvy.receivers.values()])
        out.append(('sources (simulations)', src,
                    {'marker': '^', 'ms': 8, 'c': 'C3', 'ls': ''}))
        out.append(('receivers (simulations)', rec,
                    {'marker': 'v', 'ms': 5, 'c': 'C0', 'ls': ''}))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--size', type=int, default=c.SOLVE,
                        help=f'cells per direction: {c.SOLVE} (solves, '
                             f'simulations) or {c.KERNEL} (kernels, fields)')
    parser.add_argument('--aniso', default='iso',
                        choices=['iso', 'vti', 'tri'])
    parser.add_argument('--zoom', type=float, default=None,
                        help='show only +/- this distance (m)')
    args = parser.parse_args()

    grid, model = c.grid_and_model(args.size, args.aniso)
    if not hasattr(grid, 'plot_3d_slicer'):
        sys.exit('emg3d.TensorMesh is not a discretize mesh; '
                 'install discretize')
    print(grid)

    prop, name = model.property_x, 'x'
    if args.aniso != 'iso':
        prop, name = model.property_z, 'z'

    fig = plt.figure(figsize=(11, 8))
    lims = {}
    if args.zoom is not None:
        lims = {k: (-args.zoom, args.zoom) for k in ('xlim', 'ylim', 'zlim')}
    grid.plot_3d_slicer(
        np.log10(prop).ravel('F'),
        xslice=0, yslice=0, zslice=-600,  # through the block
        pcolor_opts={'cmap': 'Spectral_r', 'edgecolor': '0.3',
                     'linewidth': 0.15 if args.size <= 32 else 0.05},
        clim=[np.log10(0.3), np.log10(50)], fig=fig, **lims,
    )

    # Panels of the slicer: x-y, x-z, and z-y (z along the horizontal axis).
    ax_xy, ax_xz, ax_zy = fig.axes[:3]
    for label, pts, style in electrodes(args.size):
        style = {'c': 'k', 'zorder': 20, **style}
        ax_xy.plot(pts[:, 0], pts[:, 1], label=label, **style)
        ax_xz.plot(pts[:, 0], pts[:, 2], **style)
        ax_zy.plot(pts[:, 2], pts[:, 1], **style)
    fig.legend(loc='lower right', fontsize=8)

    fig.suptitle(f'emg3d benchmark model, {args.size}³ ({args.aniso}): '
                 f'log10 resistivity {name} (Ω·m)')
    plt.show()


if __name__ == '__main__':
    main()
