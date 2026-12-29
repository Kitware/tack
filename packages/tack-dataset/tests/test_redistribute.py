# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``redistribute`` and ``kd_cuts``: every cell owned by one region, sent to every region
its box meets, with its points' and its own values; the same over MPI ranks
(``_redistribute_mpi.py``) as in one process."""

import numpy as np
import pytest

import tack
import tack.dataset as td
from tack.dataset.ghosts import Ghosts

pytestmark = pytest.mark.quick


def _field(x):
    return x[:, 0] + 2.0 * x[:, 1] - 0.5 * x[:, 2]


def _mesh(n=7, curvilinear=False):
    grid = td.uniform_grid((n, n, n), spacing=(1.0 / (n - 1),) * 3)
    x = np.asarray(grid.positions(), np.float64)
    if curvilinear:
        x = x + 0.04 * np.sin(2 * np.pi * x) * np.sin(np.pi * x[:, [1, 2, 0]])
        grid = td.DataSet(td.StructuredTopology((n, n, n)), x.astype(np.float32))
    grid.fields["f"] = td.Field(td.H1(grid, 1), tack.array(_field(x).astype(np.float32)))
    return grid


def _with_cell_ids(data):
    data.fields["id"] = td.Field(td.Constant(data),
                                 tack.array(np.arange(data.num_cells, dtype=np.int32)))
    return data


def interleaved(parts=3):
    """A tetrahedral mesh dealt to ``parts`` pieces cell by cell, round robin: every
    piece's box is the whole mesh's, so no planes order them."""
    whole = _with_cell_ids(td.tetrahedralize(_mesh()))
    return whole, [td.extract_cells(whole, np.arange(k, whole.num_cells, parts))
                   for k in range(parts)]


def _boxes(data):
    x = data.world_positions() if hasattr(data, "world_positions") else data.positions()
    x = np.asarray(x, np.float64)
    offsets = tack.arrays.materialize(data.topology.offsets).numpy()
    ids = tack.arrays.materialize(data.topology.connectivity).numpy()
    at = x[ids]
    return (np.minimum.reduceat(at, offsets[:-1], axis=0),
            np.maximum.reduceat(at, offsets[:-1], axis=0))


def described(out, cuts):
    """Each region: its own cells' ids sorted, its duplicates' ids sorted, and whether
    every point's value is the field's at its position."""
    regions = []
    for k, piece in enumerate(out):
        marks = piece.ghosts.cells.numpy()
        ids = piece.fields["id"].values.numpy()
        own = (marks & int(Ghosts.DUPLICATECELL)) == 0
        x = np.asarray(piece.positions(), np.float64) + np.asarray(piece.origin)
        right = bool(np.allclose(piece.fields["f"].values.numpy(), _field(x), atol=1e-5))
        regions.append((sorted(ids[own].tolist()), sorted(ids[~own].tolist()), right))
    return regions


def test_every_cell_is_owned_once_and_sent_where_it_meets():
    """Interleaved pieces, redistributed into three regions: each cell is owned by the
    region holding its box's centre, and is in every region its box meets, its
    points' values with it."""
    whole, pieces = interleaved()
    data = td.PartitionedDataSet(pieces)
    cuts = td.kd_cuts(data, parts=3)
    out = td.redistribute(data, cuts)
    assert len(out) == 3
    lo, hi = _boxes(whole)
    owner = cuts.region_of((lo + hi) / 2)
    seen = []
    for k, (own, copies, right) in enumerate(described(out, cuts)):
        assert right
        assert own == sorted(np.flatnonzero(owner == k).tolist())
        r = np.array(cuts.regions[k])
        meets = np.all(lo <= r[1::2] + 1e-6, axis=1) & np.all(hi >= r[::2] - 1e-6, axis=1)
        assert sorted(own + copies) == np.flatnonzero(meets).tolist()
        seen += own
    assert sorted(seen) == list(range(whole.num_cells))
    counts = [len(own) for own, _, _ in described(out, cuts)]
    assert max(counts) - min(counts) <= 0.2 * whole.num_cells / 3


def test_a_curvilinear_grids_pieces_are_redistributed_as_hexahedra():
    """A curvilinear grid's pieces with a ghost layer overlap in space: their own cells
    (ghosts left behind) go out as hexahedra, each owned once."""
    grid = _with_cell_ids(_mesh(curvilinear=True))
    pieces = td.split(grid, (2, 2, 1), ghost_layers=1)
    out = td.redistribute(pieces, td.kd_cuts(pieces, parts=2))
    owned = []
    for piece in out:
        assert isinstance(piece.topology, td.UnstructuredTopology)
        marks = piece.ghosts.cells.numpy()
        owned += piece.fields["id"].values.numpy()[(marks & 1) == 0].tolist()
    assert sorted(owned) == list(range(grid.num_cells))


def test_cuts_cover_the_cells_and_order_them():
    """The regions together are the cells' box, and every point is in one region."""
    whole, pieces = interleaved()
    cuts = td.kd_cuts(td.PartitionedDataSet(pieces), parts=4)
    lo, hi = _boxes(whole)
    r = np.array(cuts.regions)
    assert np.allclose(r[:, ::2].min(axis=0), lo.min(axis=0))
    assert np.allclose(r[:, 1::2].max(axis=0), hi.max(axis=0))
    assert len(cuts.tree) == 3
    inside = np.random.default_rng(0).uniform(lo.min(axis=0), hi.max(axis=0), (200, 3))
    regions = cuts.region_of(inside)
    for p, k in zip(inside, regions):
        box = cuts.regions[k]
        assert all(box[2 * a] <= p[a] <= box[2 * a + 1] for a in range(3))


def _measure(data):
    """The cells' total length, area or volume."""
    return float(td.integrate(data, fields=[]).measure)


@pytest.mark.parametrize("surface", [False, True])
def test_split_cuts_cells_at_the_planes(surface):
    """``boundary="split"``: each region holds only what lies in it, no copies, and the
    regions' measures add up to the whole's; a linear field's values are its own at
    the new points. A surface (geometry) as a solid."""
    whole, pieces = interleaved()
    if surface:
        whole = td.extract_surface(_mesh())
        pieces = [td.extract_cells(whole, np.arange(k, whole.num_cells, 3)) for k in range(3)]
    data = td.PartitionedDataSet(pieces)
    cuts = td.kd_cuts(data, parts=3)
    out = td.redistribute(data, cuts, boundary="split", fields=["f"])
    total = 0.0
    for k, piece in enumerate(out):
        assert ((piece.ghosts.cells.numpy() & int(Ghosts.DUPLICATECELL)) == 0).all()
        x = np.asarray(piece.positions(), np.float64) + np.asarray(piece.origin)
        r = np.array(cuts.regions[k])
        assert (x >= r[::2] - 1e-6).all() and (x <= r[1::2] + 1e-6).all()
        assert np.allclose(piece.fields["f"].values.numpy(), _field(x), atol=1e-5)
        total += _measure(piece)
    assert total == pytest.approx(_measure(whole), rel=1e-5)


def test_clipping_planes_bound_a_region_where_it_meets_another():
    """A region's clipping planes are its faces inside the domain, normals inward:
    every point of the region is on their inner side, the domain's faces left out."""
    cuts = td.kd_cuts(td.PartitionedDataSet(interleaved()[1]), parts=4)
    for k, region in enumerate(cuts.regions):
        planes = cuts.clipping_planes(k)
        assert 1 <= len(planes) <= 6
        centre = np.array([(region[0] + region[1]) / 2, (region[2] + region[3]) / 2,
                           (region[4] + region[5]) / 2])
        for origin, normal in planes:
            assert np.dot(centre - origin, normal) > 0


@pytest.mark.parametrize("cells", ["hexahedra", "tetrahedra"])
def test_curved_cells_and_higher_orders_come_with_their_nodes(cells, f64_backend):
    """A geometry bent at order 2, a cubic in H1 of order 3 and in L2 of order 3: each
    region's own cells keep them, every value the field's at the region mesh's own
    nodes, and the regions' curved volumes add up to the whole's. A curved cell goes
    to every region the box of its nodes reaches, widened for its bulge."""
    from test_ghost_cells_high_order import _cubic, _pieces, _whole

    pieces = _pieces(cells)
    cuts = td.kd_cuts(pieces, parts=3)
    out = td.redistribute(pieces, cuts, fields=["h", "w"])
    total = 0.0
    for piece, before in zip(out, [pieces[0]] * len(out)):
        assert repr(piece.geometry.space) == repr(before.geometry.space)
        for name in ("h", "w"):
            field = piece.fields[name]
            assert type(field.space) is type(before.fields[name].space)
            assert field.space.order == before.fields[name].space.order
            expected = td.interpolate(piece, _cubic, field.space, dtype=tack.f64)
            np.testing.assert_array_equal(field.values.numpy(), expected.values.numpy(),
                                          err_msg=name)
        own = (piece.ghosts.cells.numpy() & int(Ghosts.DUPLICATECELL)) == 0
        total += _measure(td.extract_cells(piece, np.flatnonzero(own)))
    assert total == pytest.approx(_measure(_whole(cells)), rel=1e-12)


def test_what_redistribute_refuses():
    """Polyhedra, an L2 field whose order varies by cell, and a split of a curved
    geometry are not carried yet."""
    polyhedra = td.PartitionedDataSet([td.as_polyhedra(_mesh(4))])
    with pytest.raises(NotImplementedError, match="#700"):
        td.redistribute(polyhedra, td.Cuts([], [(0, 1, 0, 1, 0, 1)]))
    with pytest.raises(KeyError):
        td.redistribute(td.PartitionedDataSet([_mesh(4)]), fields=["missing"])
    from test_ghost_cells_high_order import _pieces as _bent_pieces

    bent = _bent_pieces("hexahedra")
    with pytest.raises(NotImplementedError, match="order varies"):
        td.redistribute(bent, fields=["p"])
    with pytest.raises(NotImplementedError, match="split"):
        td.redistribute(bent, fields=["h"], boundary="split")
    with pytest.raises(ValueError, match="boundary"):
        td.redistribute(td.PartitionedDataSet([_mesh(4)]), boundary="clip")


def test_redistribute_over_mpi_ranks(mpiexec):
    """Over 2 and 3 MPI ranks, each rank holding its share of interleaved pieces: each
    rank's region is what one process makes of it."""
    import os

    script = os.path.join(os.path.dirname(__file__), "_redistribute_mpi.py")
    for ranks in (2, 3):
        done = mpiexec(ranks, script)
        assert "ok" in done.stdout, done.stdout + done.stderr


# -- AMR hierarchies (#707) -------------------------------------------------------

def _hierarchy():
    from test_amr import amr_of, image
    from test_box_set import SPECS, _with_vectors

    return amr_of([[_with_vectors(image(lo, cells, h)) for lo, cells in level]
                   for level, h in zip(SPECS[3], (1.0, 0.5, 0.25))], [2, 2])


@pytest.mark.parametrize("parts", [1, 2, 3, 4])
def test_a_hierarchys_kd_cuts_are_the_readers_regions(parts):
    """``kd_cuts`` of a hierarchy is ``kd_regions`` by whole boxes' cells, in world
    coordinates on level 0's faces; each box's region by its centre is what the
    readers' ``deal`` gives it."""
    from tack.dataset._kd import deal, kd_regions, level0_extents

    amr = _hierarchy()
    cuts = td.kd_cuts(amr, parts=parts)
    every = [amr.boxes(level) for level in range(amr.num_levels)]
    extents = level0_extents(every, amr.ratios)
    cells = np.prod(np.concatenate(every)[:, 1] - np.concatenate(every)[:, 0], axis=1)
    regions, tree = kd_regions(*amr.domain, extents, cells, parts, whole=True)
    spacing, origin = 1.0, 0.0                              # level 0's lattice
    assert [tuple(r) for r in cuts.regions] == [
        tuple(float(origin + spacing * c[a]) for a in range(3) for c in (lo, hi))
        for lo, hi in regions]
    assert [node[0] for node in cuts.tree] == [node[0] for node in tree]
    centres = extents.mean(axis=1) * spacing + origin
    np.testing.assert_array_equal(cuts.region_of(centres),
                                  deal(*amr.domain, extents, cells, parts))


def test_a_hierarchy_redistributed_in_one_process_is_itself():
    amr = _hierarchy()
    out = td.redistribute(amr)
    assert out.cuts is not None and len(out.cuts.regions) == 1
    for (level, box), (other_level, other) in zip(amr, out, strict=True):
        assert level == other_level and box.topology.offset == other.topology.offset
        for name in box.fields.keys():
            np.testing.assert_array_equal(box.fields[name].values.numpy(),
                                          other.fields[name].values.numpy())
        np.testing.assert_array_equal(box.ghosts.cells.numpy(), other.ghosts.cells.numpy())


def test_what_a_hierarchys_redistribute_refuses():
    amr = _hierarchy()
    with pytest.raises(ValueError, match="boundary='duplicate'"):
        td.redistribute(amr, boundary="split")
    with pytest.raises(ValueError, match="a weight a box"):
        td.kd_cuts(amr, weights=[1.0])
    mesh = td.PartitionedDataSet([td.tetrahedralize(td.uniform_grid((3, 3, 3)))])
    with pytest.raises(ValueError, match="hierarchy's"):
        td.kd_cuts(mesh, weights=[1.0])


def test_a_hierarchy_over_mpi_ranks(mpiexec):
    """On 2 and 3 ranks (``_amr_redistribute_mpi.py``)."""
    import os

    script = os.path.join(os.path.dirname(__file__), "_amr_redistribute_mpi.py")
    for ranks in (2, 3):
        done = mpiexec(ranks, script)
        assert done.returncode == 0 and "ok" in done.stdout, done.stdout + done.stderr
