# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""In situ analysis of an AMReX simulation: Tack filters over its MultiFabs, read where
they are.

A two-level hierarchy of MultiFabs, each box's FAB holding a density and a velocity
(components one after another) over the box grown by two ghost layers, as a solver
keeps them. Each box becomes a dataset of its own cells whose fields are windows of
its FAB (``tack.arrays.Window``, the velocity ``tack.arrays.Components`` of three),
and the box set's filters read every box at once through a table of the FABs'
addresses: no copy, no ghost cell read. A "step" then writes the FABs in place, as
the solver would, and the next analysis sees it.

Needs pyAMReX (``amrex.space3d``, a CPU build); run on the CPU.
"""

import argparse
import ctypes

import amrex.space3d as amr
import numpy as np

import tack
import tack.dataset as td
from tack.arrays import Components, Window

NGROW = 2          # ghost layers, as the solver's state has them
RATIO = 2


def multifab(boxes, ncomp):
    """A MultiFab over ``boxes`` (each ``(lo, hi)``, inclusive), ``NGROW`` ghost layers,
    its ghosts NaN until the solver fills them."""
    ba = amr.BoxArray(amr.Vector_Box([amr.Box(amr.IntVect(*lo), amr.IntVect(*hi))
                                      for lo, hi in boxes]))
    mf = amr.MultiFab(ba, amr.DistributionMapping(ba), ncomp, NGROW)
    mf.set_val(np.nan)
    return mf


def fab_view(mf, mfi):
    """The FAB at ``mfi`` as NumPy, ``(components, z, y, x)`` over the grown box, and its
    address: a pyAMReX ``Array4`` exports ``__array_interface__``, not DLPack."""
    face = mf.array(mfi).__array_interface__
    shape = tuple(face["shape"])
    address = face["data"][0]
    buffer = (ctypes.c_double * int(np.prod(shape))).from_address(address)
    return np.frombuffer(buffer, np.float64).reshape(shape), address

def fill(mf, h, time):
    """The solver's state at ``time``: each valid cell's density and velocity from its
    centre (cell spacing ``h``)."""
    for mfi in mf:
        valid = mfi.validbox()
        fab, _ = fab_view(mf, mfi)
        lo, hi = valid.small_end, valid.big_end
        z, y, x = np.meshgrid(*((np.arange(lo[a], hi[a] + 1) + 0.5) * h for a in (2, 1, 0)),
                              indexing="ij")
        inner = tuple(slice(NGROW, NGROW + hi[a] - lo[a] + 1) for a in (2, 1, 0))
        fab[(0, *inner)] = np.sin(x + time) * np.cos(y) + z
        fab[(1, *inner)] = -y
        fab[(2, *inner)] = x
        fab[(3, *inner)] = time


def boxes_of(mf, h):
    """Each box of ``mf`` as a dataset of its own cells, its fields windows of its FAB,
    in place."""
    out = []
    for mfi in mf:
        valid = mfi.validbox()
        lo, hi = list(valid.small_end), list(valid.big_end)
        cells = [hi[a] - lo[a] + 1 for a in range(3)]
        grown = [n + 2 * NGROW for n in cells]
        size = int(np.prod(grown))
        _, address = fab_view(mf, mfi)
        values = tack.array_from_ptr(address, (4 * size,), tack.f64, writable=True)

        def window(c, values=values, size=size, grown=grown, cells=cells):
            return Window(values[c * size:(c + 1) * size], grown, (NGROW,) * 3, cells)

        grid = td.uniform_grid(tuple(n + 1 for n in cells),
                               origin=tuple(lo[a] * h for a in range(3)), spacing=(h,) * 3)
        box = td.DataSet(td.StructuredTopology(tuple(n + 1 for n in cells), offset=tuple(lo)),
                         grid.geometry.values)
        box.fields["density"] = td.Field(td.Constant(box), window(0))
        box.fields["velocity"] = td.Field(td.Constant(box),
                                          Components(window(1), window(2), window(3)))
        out.append(box)
    return out


def valid_values(mf, component):
    """Every valid cell's ``component``, through NumPy (the check)."""
    out = []
    for mfi in mf:
        fab, _ = fab_view(mf, mfi)
        out.append(fab[component, NGROW:-NGROW, NGROW:-NGROW, NGROW:-NGROW].reshape(-1))
    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arch", default="cpu", choices=["cpu"])
    args = parser.parse_args()
    tack.set_default_device(args.arch)
    amr.initialize([])
    try:
        h0 = 1.0 / 32
        coarse = multifab([((x, y, z), (x + 15, y + 15, z + 15))
                           for z in (0, 16) for y in (0, 16) for x in (0, 16)], 4)
        fine = multifab([((16, 16, 16), (31, 31, 31)), ((32, 16, 16), (47, 31, 31))], 4)
        for time in (0.0, 0.25):                 # two steps of the solver
            fill(coarse, h0, time)
            fill(fine, h0 / RATIO, time)
            hierarchy = td.AMRDataSet([boxes_of(coarse, h0), boxes_of(fine, h0 / RATIO)],
                                      [RATIO])
            data = hierarchy.box_set()
            assert all(type(f.values).__name__ == "_BoxGridTable"
                       for f in data.fields.values()), "read in place through tables"
            densities = data.fields["density"].values.numpy()
            expected = np.concatenate([valid_values(coarse, 0), valid_values(fine, 0)])
            assert np.array_equal(densities, expected), "the FABs' valid cells, no ghost"
            speed = td.magnitude(hierarchy, "velocity").values.numpy()
            assert np.isfinite(speed).all()
            hot = td.threshold(hierarchy, "density", 1.0, 1e30)
            integrals = td.integrate(hierarchy, ["density"])
            print(f"t = {time}: {hierarchy.num_levels} levels, {len(list(hierarchy))} boxes; "
                  f"{hot.num_cells} cells above 1.0; density integral "
                  f"{integrals.values['density']:.6f}; speed up to {speed.max():.4f}")
    finally:
        amr.finalize()


if __name__ == "__main__":
    main()
