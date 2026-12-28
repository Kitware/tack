# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``merge_points``: a dataset's coincident points made one, as VTK's
vtkStaticCleanUnstructuredGrid and Viskores' CleanGrid merge them."""

from types import SimpleNamespace

import numpy as np

import tack
from tack import arrays
from tack.algorithms.scan import exclusive_scan
from tack.dataset import ids
from tack.dataset.algorithms._common import _length
from tack.dataset.algorithms.connected_components import _hook_near, _jump
from tack.dataset.carry import Same, Take, carry
from tack.dataset.ghosts import visible
from tack.dataset.point_locator import cached_point_locator
from tack.dataset.polyhedra import (
    PolygonalTopology,
    PolyhedralTopology,
    PolylineTopology,
    _counting,
    _match_rings,
    _match_rings_on,
    _side_counts,
)
from tack.dataset.spaces import H1
from tack.dataset.topology import StructuredTopology, UnstructuredTopology
from tack.runtime.dispatch import get_backend, on_inputs_device

__all__ = ["merge_points"]


@tack.kernel
def _roots(labels, flags):
    for p in range(flags.shape[0]):
        flags[p] = 1 if labels[p] == p else 0


@tack.kernel
def _numbered(labels, index, new_id, kept):
    # Each point's merged point is its root's number; each root is kept there.
    for p in range(labels.shape[0]):
        r = labels[p]
        new_id[p] = index[r]
        if r == p:
            kept[index[p]] = p


@tack.kernel
def _run_starts(positions, order, flags):
    # 1 where a point, in the order of its coordinates' bits, starts a run of equal
    # coordinates: compared as numbers, so a NaN starts its own.
    for i in range(flags.shape[0]):
        start = 1
        if i > 0:
            a = positions[order[i]]
            b = positions[order[i - 1]]
            if a[0] == b[0] and a[1] == b[1] and a[2] == b[2]:
                start = 0
        flags[i] = start


@tack.kernel
def _run_starts_by_bits(keys, order, nan, flags):
    # ``_run_starts`` over the coordinates' bits (-0 made 0), for positions a device
    # without f64 cannot hold: equal bits are equal numbers, but for NaNs, which
    # ``nan`` marks and which start their own runs as they do there.
    for i in range(flags.shape[0]):
        start = 1
        if i > 0 and nan[order[i]] == 0:
            a = keys[order[i]]
            b = keys[order[i - 1]]
            if a[0] == b[0] and a[1] == b[1] and a[2] == b[2]:
                start = 0
        flags[i] = start


@tack.kernel
def _renumbered(connectivity, new_id, out):
    for e in range(out.shape[0]):
        out[e] = new_id[connectivity[e]]


def _renumber(point_ids, new_id, dtype):
    out = tack.empty((max(arrays.size_of(point_ids), 1),), dtype)
    if arrays.size_of(point_ids):
        _renumbered(point_ids, new_id, out)
    return out if arrays.size_of(point_ids) else tack.empty((0,), dtype)


@tack.kernel
def _candidates(face_offsets, face_points, side_counts, flags):
    # 1 where a face, renumbered, may become one with another: one cell holds it (a
    # face with a cell on each side can take no other), and it has at least three
    # different points (under three it has no area, and is matched with nothing).
    for f in range(flags.shape[0]):
        first = face_offsets[f]
        n = 0
        for i in range(first, face_offsets[f + 1]):
            new = 1
            for j in range(first, i):
                if face_points[j] == face_points[i]:
                    new = 0
            n += new
        one_sided = side_counts[2 * f] + side_counts[2 * f + 1] == 1
        flags[f] = 1 if one_sided and n >= 3 else 0


@tack.func
def _least(face_offsets, face_points, f):
    # A face's smallest point: every copy of the face has it.
    least = face_points[face_offsets[f]]
    for i in range(face_offsets[f] + 1, face_offsets[f + 1]):
        least = min(least, face_points[i])
    return least


@tack.kernel
def _mark_least(face_offsets, face_points, flags, marks):
    # Each candidate's smallest point marked.
    for f in range(flags.shape[0]):
        if flags[f] == 1:
            marks[_least(face_offsets, face_points, f)] = tack.u8(1)


@tack.kernel
def _occupied(face_offsets, face_points, side_counts, marks, flags):
    # 2 where a face with a cell on each side (three or more different points) has a
    # candidate's smallest point: a candidate on its points would put a third cell
    # on it, which it is matched with to be caught.
    for f in range(flags.shape[0]):
        if flags[f] == 0 and side_counts[2 * f] + side_counts[2 * f + 1] == 2:
            first = face_offsets[f]
            n = 0
            for i in range(first, face_offsets[f + 1]):
                new = 1
                for j in range(first, i):
                    if face_points[j] == face_points[i]:
                        new = 0
                n += new
            if n >= 3 and marks[_least(face_offsets, face_points, f)] == 1:
                flags[f] = 2


@tack.kernel
def _taken(flags, take):
    for f in range(flags.shape[0]):
        take[f] = 1 if flags[f] > 0 else 0


@tack.kernel
def _compact(flags, slots, out):
    for i in range(flags.shape[0]):
        if flags[i] > 0:
            out[slots[i]] = i


@tack.kernel
def _group_sizes(ring_face, sizes):
    for i in range(ring_face.shape[0]):
        tack.atomic_add(sizes, ring_face[i], 1)


@tack.kernel
def _third_cells(faces, flags, ring_face, sizes, total):
    # A face that already has a cell on each side, matched with any other face:
    # more than two cells meet at it.
    for i in range(faces.shape[0]):
        if flags[faces[i]] == 2 and sizes[ring_face[i]] > 1:
            tack.atomic_add(total, 0, 1)


@tack.kernel
def _ring_sizes(face_offsets, faces, sizes):
    for i in range(faces.shape[0]):
        sizes[i] = face_offsets[faces[i] + 1] - face_offsets[faces[i]]


@tack.kernel
def _ring_points(face_offsets, face_points, faces, ring_offsets, out):
    for i in range(faces.shape[0]):
        first = face_offsets[faces[i]]
        for j in range(ring_offsets[i + 1] - ring_offsets[i]):
            out[ring_offsets[i] + j] = face_points[first + j]


@tack.kernel
def _first_copies(faces, ring_face, ring_side, first):
    # Each matched face's first copy: the face of its ring on side 0.
    for i in range(faces.shape[0]):
        if ring_side[i] == 0:
            first[ring_face[i]] = faces[i]


@tack.kernel
def _represented(faces, ring_face, first, representative):
    for i in range(faces.shape[0]):
        representative[faces[i]] = first[ring_face[i]]


@tack.kernel
def _kept_flags(representative, flags):
    for f in range(flags.shape[0]):
        flags[f] = 1 if representative[f] == f else 0


@tack.kernel
def _kept_faces(representative, number, face_offsets, sizes, kept):
    # A kept face's size and input face, at its number.
    for f in range(representative.shape[0]):
        if representative[f] == f:
            sizes[number[f]] = face_offsets[f + 1] - face_offsets[f]
            kept[number[f]] = f


@tack.kernel
def _kept_points(kept, face_offsets, face_points, offsets, out):
    for k in range(kept.shape[0]):
        first = face_offsets[kept[k]]
        for j in range(offsets[k + 1] - offsets[k]):
            out[offsets[k] + j] = face_points[first + j]


@tack.kernel
def _cell_entries(cell_faces, cell_face_sides, representative, number, faces, sides):
    # Each cell's face is its face's representative, by its number; a cell on a
    # later copy sees the first from its other side.
    for e in range(faces.shape[0]):
        f = cell_faces[e]
        r = representative[f]
        faces[e] = number[r]
        sides[e] = cell_face_sides[e] ^ (1 if r != f else 0)


@tack.kernel
def _crowded(counts, total):
    for i in range(counts.shape[0]):
        if counts[i] > 1:
            tack.atomic_add(total, 0, 1)


def _merged_polyhedra(topology, new_id, count):
    """``topology`` on the merged points, and the faces it keeps: faces renumbered, then
    matched by point set (``_match_rings``, as ``from_cell_faces`` matches its rings),
    so the copies of a face that pieces each stored once, with one side, become one
    face with two. The first copy is the face, in its winding; a cell on a later copy,
    which runs the other way, sees the face from its other side. A face left with
    fewer than three different points has no area and is matched with nothing: it
    stays as it is, as an unstructured cell's merged corners do.

    Only faces one cell holds are matched: a face with a cell on each side can
    become one with no other (it would have three cells). Such a face is matched as
    well where a candidate could be a copy of it (it holds a candidate's smallest
    point), and one matched with any other is refused: a third cell. That leaves a mesh's
    boundary and the pieces' faces between them, and every face of a topology
    that stored each cell's faces apart (whose copies of one face, on the same
    points, may have no merged point at all). All by kernels on the topology's
    device, the matched faces' too (``_match_rings_on``). On AhmedML's 67.2M
    faces, 4.4 s for the whole ``merge_points`` on a 16-thread Xeon (0.7 on its
    RTX 4060 Ti), against 21.6 matching every face on the host."""
    idt = topology.id_dtype
    nf = topology.num_faces
    face_offsets = topology.face_offsets
    renumbered = _renumber(topology.face_points, new_id, idt)
    one = max(nf, 1)
    representative = tack.empty((one,), idt)
    if nf:
        _counting(representative)
        side_counts, _ = _side_counts(topology)
        flags = tack.empty((nf,), idt)
        _candidates(face_offsets, renumbered, side_counts, flags)
        # A face with a cell on each side is matched too where a candidate could be a
        # copy of it (the candidate's smallest point is its): a third cell there is
        # an error, which matching candidates alone would leave unseen.
        marks = tack.zeros((max(count, 1),), tack.u8)
        _mark_least(face_offsets, renumbered, flags, marks)
        _occupied(face_offsets, renumbered, side_counts, marks, flags)
        del side_counts, marks
        slots = tack.empty((nf,), idt)
        _taken(flags, slots)
        matched = int(exclusive_scan(slots, slots, nf))
        if matched:
            faces = tack.empty((matched,), idt)
            _compact(flags, slots, faces)
            sizes = tack.empty((matched,), idt)
            _ring_sizes(face_offsets, faces, sizes)
            ring_offsets = tack.empty((matched + 1,), tack.i64)
            total = int(exclusive_scan(sizes, ring_offsets, matched, close=True))
            ring_points = tack.empty((total,), renumbered.dtype)
            _ring_points(face_offsets, renumbered, faces, ring_offsets, ring_points)
            del sizes
            if count >= 2**32:                            # past the kernels' keys
                host = _match_rings(ring_offsets.numpy(), ring_points.numpy())
                out_offsets, ring_face, ring_side = (tack.array(host[i]) for i in (0, 2, 3))
                same_way = host[4]
            else:
                out_offsets, _, ring_face, ring_side, same_way = _match_rings_on(
                    tack.get_default_device(), ring_offsets, ring_points)
            groups = max(arrays.size_of(out_offsets) - 1, 1)
            members = tack.zeros((groups,), tack.i32)
            _group_sizes(ring_face, members)
            third = tack.zeros((1,), tack.i32)
            _third_cells(faces, flags, ring_face, members, third)
            third = int(third[0])
            if third:
                raise ValueError(f"{third} merged faces have more than one cell on a side: "
                                 "more than two cells meet at them")
            del members
            if same_way:
                raise ValueError(f"{same_way} faces become one with another that runs the "
                                 "same way: both their cells hold the merged face on the "
                                 "same side")
            first = tack.empty((max(arrays.size_of(out_offsets) - 1, 1),), idt)
            _first_copies(faces, ring_face, ring_side, first)
            _represented(faces, ring_face, first, representative)
            del ring_offsets, ring_points, ring_face, ring_side, first, faces
        _kept_flags(representative, flags)
        number = slots
        kept_count = int(exclusive_scan(flags, number, nf))
        del flags
    else:
        number, kept_count = tack.empty((1,), idt), 0
    sizes = tack.empty((max(kept_count, 1),), idt)
    kept_faces = tack.empty((max(kept_count, 1),), idt)
    if nf:
        _kept_faces(representative, number, face_offsets, sizes, kept_faces)
    offsets = tack.empty((kept_count + 1,), idt)
    total = int(exclusive_scan(sizes, offsets, kept_count, close=True)) if kept_count else 0
    if not kept_count:
        offsets.fill(0)
    points = tack.empty((max(total, 1),), idt)
    if kept_count:
        _kept_points(kept_faces, face_offsets, renumbered, offsets, points)
    del renumbered, sizes
    entries = arrays.size_of(topology.cell_faces)
    cell_faces = tack.empty((max(entries, 1),), idt)
    sides = tack.empty((max(entries, 1),), tack.u8)
    if entries:
        _cell_entries(topology.cell_faces, topology.cell_face_sides, representative, number,
                      cell_faces, sides)
    del representative, number
    if not total:
        points = tack.empty((0,), idt)
    if not entries:
        cell_faces, sides = tack.empty((0,), idt), tack.empty((0,), tack.u8)
    merged = PolyhedralTopology(offsets, points, topology.cell_offsets, cell_faces, sides,
                                num_points=count, id_dtype=idt)
    counts, _ = _side_counts(merged)
    crowded = tack.zeros((1,), tack.i32)
    if arrays.size_of(counts):
        _crowded(counts, crowded)
    crowded = int(crowded[0])
    if crowded:
        raise ValueError(f"{crowded} merged faces have more than one cell on a side: more "
                         "than two cells meet at them")
    if not kept_count:
        kept_faces = tack.empty((0,), idt)
    return merged, Take(kept_faces)


def _equal_labels(positions, dtype, host=None):
    """Each point's smallest point of equal coordinates, as ``_merged_ids`` with no
    tolerance labels them, by sorting: the coordinates' bits (taken on the host, a
    view; -0 made 0 first, as it equals 0) sorted by a stable radix sort, and runs
    of points whose coordinates compare equal labelled with their first.
    ``positions`` are 3-vectors (a Tack array), ``host`` the same on the host if
    the caller has them. ``positions`` may be None where ``host`` is given: the
    runs are then found from the bits, as on a device without f64 for f64
    positions. No atomics, and no locator: on AhmedML's 24M points 0.4-0.8 s
    against the union-find's 2.3-3.7."""
    from tack.dataset.buckets import _radix_order, run_firsts

    n = arrays.size_of(positions) if positions is not None else len(host)
    if host is None:
        host = arrays.to_host(positions)
    host = np.ascontiguousarray(host).reshape(n, 3)
    host = host + host.dtype.type(0)                  # -0 is 0's bits after this
    bits = host.view(np.uint32 if host.dtype.itemsize == 4 else np.uint64)
    keys = tack.array(bits, tack.vec3(tack.u32 if host.dtype.itemsize == 4 else tack.u64))
    nan = None if positions is not None else tack.array(
        np.isnan(host).any(axis=1).view(np.uint8), tack.u8)
    del host, bits
    order = _radix_order(keys, n, dtype)
    flags = tack.empty((n,), dtype)
    if positions is None:
        _run_starts_by_bits(keys, order, nan, flags)
    else:
        del keys
        _run_starts(positions, order, flags)
    return run_firsts(order, flags, dtype)


def _merged_ids(data, tolerance):
    """``(new_id, kept, count)`` for ``data``'s points within ``tolerance`` of each other
    made one: each point's merged point, each merged point's input point (its set's
    smallest), and how many there are. With no tolerance, by sorting the
    coordinates (``_equal_labels``); otherwise union-find over the points through
    the locator's bins: each pair hooks the larger root under the smaller (an
    atomic minimum), until nothing changes, so a set's root is its smallest point
    whatever the order of the hooks."""
    n = data.num_points
    dtype = ids.at_least(tack.i32, n + 1)
    if tolerance == 0:
        labels = (_equal_labels(arrays.materialize(data.geometry.values), dtype) if n
                  else tack.empty((0,), dtype))
        return _numbered_roots(labels, n, dtype)
    if dtype not in get_backend().supported_atomic_dtypes:
        raise NotImplementedError(f"merging {n} points needs {dtype} atomics, which the "
                                  f"{get_backend().name} backend does not have")
    labels = tack.arange(n, dtype=dtype)
    if n:
        grid = cached_point_locator(data).grid()
        every = tack.empty((n,), tack.u8)
        every.fill(1)
        changed = tack.zeros((1,), tack.i32)
        while True:
            changed.fill(0)
            _hook_near(grid, 0, every, float(tolerance), labels, changed)
            _jump(labels)
            if not int(changed.numpy()[0]):
                break
    return _numbered_roots(labels, n, dtype)


def _numbered_roots(labels, n, dtype):
    """``_merged_ids``' result from each point's root (``labels``): the roots numbered
    in their order, each point its root's number."""
    flags = tack.empty((max(n, 1),), dtype)
    index = tack.empty((max(n, 1),), dtype)
    count = 0
    if n:
        _roots(labels, flags)
        count = int(exclusive_scan(flags, index, n))
    new_id = tack.empty((max(n, 1),), dtype)
    kept = tack.empty((max(count, 1),), dtype)
    if n:
        _numbered(labels, index, new_id, kept)
    return new_id, (kept if count else tack.empty((0,), dtype)), count


@on_inputs_device
def merge_points(data, tolerance=0.0, fields=None):
    """Makes each set of coincident points one.

    Points at most ``tolerance`` apart join, and so do chains of them, so a
    set may span more than ``tolerance``. A set becomes the point of its
    smallest id, which keeps that point's position, point fields, ghost marks
    and global id; the merged points keep the order of those ids, and the
    cells are the same cells on them, a cell's corners that merged kept as
    they are. Cell fields are unchanged. It is for meshes written without
    merging their points (each piece of a simulation's output storing a point
    once for every cell or block that uses it), which nothing can stitch by
    matching points across cells or pieces until each point is one.

    A polyhedral topology's faces are matched again on the merged points: the
    copies of a face that pieces each stored once, with one cell, become one
    face with both (OpenFOAM's processor boundaries, written without
    merging), its first copy kept with its values on faces. Polygonal and
    polyline topologies derive their facets from the merged loops and lines.
    Hidden cells are dropped first, as every filter that makes cells drops
    them.

    Parameters
    ----------
    data : DataSet
        The dataset: an unstructured, polyhedral, polygonal or polyline
        topology (a structured grid's points are its lattice), with an
        order-1 ``H1`` geometry.
    tolerance : float or quantity, optional
        The farthest apart two points that join may be, inclusive, in the
        spatial unit, or a quantity (``"1e-9 m"``); 0, the default, merges
        only points of equal coordinates. It should be far below the distance
        between points that are not copies, since every point compares itself
        with every point that close.
    fields : sequence, optional
        The fields to carry, by key: ``None`` (default) for all, an empty
        list for none.

    Returns
    -------
    DataSet
        The dataset on the merged points.

    Raises
    ------
    ValueError
        If ``tolerance`` is negative, or merged faces of polyhedra are wound
        the same way or have more than one cell on a side.
    TypeError
        If the topology is structured, or the geometry is not order-1 ``H1``.
    NotImplementedError
        If the topology is of another kind, or the device lacks the atomics
        the ids need.
    """
    tolerance = _length(data, tolerance, "merge_points's tolerance")
    if not tolerance >= 0:
        raise ValueError(f"tolerance must be at least zero, not {tolerance!r}")
    if isinstance(data.topology, StructuredTopology):
        raise TypeError("merge_points takes an unstructured topology: a structured "
                        "grid's points are its lattice")
    if not isinstance(data.topology, (UnstructuredTopology, PolyhedralTopology,
                                      PolylineTopology)):
        raise NotImplementedError(f"merge_points of a {type(data.topology).__name__} is "
                                  f"not supported yet")
    if not isinstance(data.geometry.space, H1) or data.geometry.space.order != 1:
        raise TypeError("merge_points needs an order-1 H1 geometry: one position per point")
    data = visible(data)
    topology = data.topology
    new_id, kept, count = _merged_ids(data, tolerance)
    faces = None
    if isinstance(topology, PolygonalTopology):
        merged = PolygonalTopology(topology.loop_offsets,
                                   _renumber(topology.loop_points, new_id, data.id_dtype),
                                   num_points=count, id_dtype=data.id_dtype)
    elif isinstance(topology, PolyhedralTopology):
        merged, faces = _merged_polyhedra(topology, new_id, count)
    elif isinstance(topology, PolylineTopology):
        merged = PolylineTopology(topology.line_offsets,
                                  _renumber(topology.line_points, new_id, data.id_dtype),
                                  num_points=count, id_dtype=data.id_dtype)
    elif topology.has_polyhedra:
        # The polyhedra's faces matched again as a polyhedral topology's are, the
        # shapes beside them renumbered. Face ids change (the shapes' faces come
        # after the polyhedra's), so values on faces are not carried.
        polyhedra, _ = _merged_polyhedra(SimpleNamespace(
            num_faces=topology.num_polyhedral_faces, face_offsets=topology.face_offsets,
            face_points=topology.face_points, cell_offsets=topology.cell_face_offsets,
            cell_faces=topology.cell_faces, cell_face_sides=topology.cell_face_sides,
            num_cells=topology.num_cells, id_dtype=topology.id_dtype), new_id, count)
        merged = UnstructuredTopology(
            topology.types, topology.offsets,
            _renumber(topology.connectivity, new_id, data.id_dtype), num_points=count,
            polyhedra=(polyhedra.face_offsets, polyhedra.face_points, polyhedra.cell_offsets,
                       polyhedra.cell_faces, polyhedra.cell_face_sides))
    else:
        merged = UnstructuredTopology(topology.types, topology.offsets,
                                      _renumber(topology.connectivity, new_id, data.id_dtype),
                                      num_points=count)
    return carry(data, merged, points=Take(kept), cells=Same(), faces=faces, fields=fields)
