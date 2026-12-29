# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Block-structured adaptive mesh refinement: ``AMRDataSet``, levels of structured
boxes, each finer than the one before, as VTK's ``vtkOverlappingAMR`` and
AMReX's hierarchy of ``BoxArray``s.

The hierarchy is defined in index space alone, as AMReX defines it. A box of
level ``l`` is a cell-index box ``[lo, hi)`` of its level; level ``l + 1``'s
indices are level ``l``'s times the refinement ratio between them (one per
axis). A box is an ordinary dataset whose ``StructuredTopology.offset`` is
``lo``. Its geometry is whatever the box's is -- an image's
``UniformCoordinates``, a rectilinear grid's axes, a curvilinear grid's
positions -- since which cells and points a finer level covers is a matter of
integer boxes, not of positions. That is what VTK's images-only AMR lacks.

Making the hierarchy marks what each box holds that another holds better
(``Ghosts``):

- ``REFINEDCELL``: a cell a finer level's box covers. Its data are valid but
  superseded: filters that make new cells leave it out, and reductions skip
  it, so each region of space counts once.
- ``REFINEDPOINT`` (a Tack bit; VTK has none): a point at whose location a
  finer level has a point. A coarse point on the edge of a refined region is
  one, so each location counts once, at the finest level holding it.
- ``DUPLICATEPOINT``: a point a sibling box with a lower global index also
  holds. Sibling boxes abut, each with its own points on their shared face.

The boxes of every rank are gathered when the hierarchy is made
(``boxes(level)``), as VTK's metadata and AMReX's ``BoxArray`` are replicated,
so the marks need no other communication.
"""

import contextlib
import itertools

import numpy as np

import tack
from tack import arrays
from tack.algorithms import exclusive_scan, segment_reduce
from tack.dataset import _box_pairs
from tack.dataset.dataset import DataSet
from tack.dataset.ghosts import Ghosts
from tack.dataset.partitioned import PartitionedDataSet, _one_time
from tack.dataset.topology import StructuredTopology

__all__ = ["AMRDataSet"]


def _refused(what):
    """What a filter that does not take a hierarchy says, naming itself."""
    from tack.dataset.box_set import FILTERS

    return (f"{what} does not take an AMRDataSet. Run it on the hierarchy's box set, "
            f"amr.box_set(), on each box (for level, box in amr), or on one level "
            f"(amr.levels[k], if it takes a PartitionedDataSet). Filters that take a "
            f"hierarchy: {', '.join(FILTERS)}.")


class AMRDataSet:
    """Holds a block-structured AMR hierarchy, as VTK's ``vtkOverlappingAMR`` and AMReX's.

    The hierarchy has levels of structured boxes, each level finer than the
    one before. Every box has a ``StructuredTopology`` (all of one dimension)
    whose ``offset`` is its first cell's index in its level, and any
    structured geometry: an image, a rectilinear grid or a curvilinear grid.
    The boxes it holds are copies of those given with their marks computed
    (``REFINEDCELL``, ``REFINEDPOINT``, siblings' ``DUPLICATEPOINT``; other
    bits kept), sharing their topology, geometry and fields. Iterating over it
    gives ``(level, box)`` for this rank's boxes, coarsest level first.

    Parameters
    ----------
    levels : sequence of PartitionedDataSet or sequence of list of DataSet
        This rank's boxes of each level.
    ratios : sequence of int or sequence of tuple of int, optional
        ``ratios[l]`` refines level ``l`` into ``l + 1``: a whole number, or
        one per axis.
    domain : tuple of array_like, optional
        Level 0's cell-index box ``(lo, hi)``, ``hi`` exclusive; by default
        its boxes' bounding box.
    world : tack.communication.World, optional
        Where the other ranks' boxes are; by default the levels' own, else
        this process.

    Raises
    ------
    ValueError
        If there are no levels or no boxes, boxes differ in dimension, the
        ratios are not one per pair of levels of whole numbers of at least 1,
        level 0 reaches outside ``domain``, boxes of a level overlap, a box of
        level ``l + 1``, coarsened, is not within level ``l``'s boxes (proper
        nesting), image boxes of a level are not on one lattice (one spacing,
        one origin, axis-aligned: VTK's model), a box has ghost cells
        (``DUPLICATECELL``), or boxes' geometries are in different known units
        or the boxes are at different times.
    TypeError
        If a box is not a ``DataSet`` of a ``StructuredTopology``.
    """

    def __init__(self, levels, ratios=(), domain=None, world=None):
        levels = list(levels)
        if not levels:
            raise ValueError("an AMRDataSet has at least one level")
        self.world = _world(levels, world)
        given = [list(lvl) for lvl in levels]
        self.dimension = self._dimension(given)
        self.ratios = self._ratios(ratios, len(given))
        self._gather(self._indices(given))
        self._made(given, domain)

    def _made(self, given, domain, added=None, own=False, nested=False):
        """The rest of the hierarchy, from its boxes' indices (``_boxes``, ``_first``) and
        ``given``, this rank's of each level. ``added``: the boxes ``from_leaves``
        added, a mask a level. ``own``: the boxes are this hierarchy's to change.
        ``nested``: they are known to nest (``_amr_leaves.completed``'s do)."""
        #: Each box's arrays' cell-index box: the box itself, or grown by ghost
        #: layers (``ghost_cells``).
        self._extents = [b.copy() for b in self._boxes]
        #: Whether ``from_leaves`` added each box, a level.
        self._added = added or [np.zeros(len(b), bool) for b in self._boxes]
        self.layers = 0
        self._fills = None
        self.domain = self._domain(domain)
        self._check(given, nested=nested)
        self.levels = tuple(PartitionedDataSet(pieces, self.world)
                            for pieces in _with_marks(self, given, own))

    def _made_of(self, store, leaves, domain, added, nested=False, marks=None):
        """As `_made`, of a table (``_box_store``): ``leaves`` the boxes of each level it
        was made from, for their checks and marks; none where it was made of arrays, whose
        ``marks``, if any, are given as the table's: ``{"cells", "points"}``, an array a
        device, or None."""
        from tack.dataset._box_store import StoredPieces

        self._extents = [b.copy() for b in self._boxes]
        self._added = added or [np.zeros(len(b), bool) for b in self._boxes]
        self.layers = 0
        self._fills = None
        self.domain = self._domain(domain)
        self._check(leaves, store, nested)
        ids = np.concatenate([self._first[level] + np.arange(n, dtype=np.int64)
                              for level, n in enumerate(np.diff(store.level_starts))])
        covers = [self._covers(level) for level in range(self.num_levels)]
        given = None
        if any(piece._ghosts is not None for pieces in leaves for piece in pieces):
            given = [None] * len(store)
            for level, pieces in enumerate(leaves):     # a level's leaves come first
                at = int(store.level_starts[level])
                given[at:at + len(pieces)] = [piece._ghosts for piece in pieces]
        store.marks = {"cells": [], "points": []}
        for p, device in enumerate(store.devices):
            ks, met = store.members[p], {}
            for kind, starts in store.starts.items():
                if marks is not None:
                    kept = None if marks[kind] is None else marks[kind][p]
                else:
                    kept = None if given is None else [getattr(given[k], kind, None) for k in ks]
                store.marks[kind].append(_device_marks(
                    device, kind, starts[p], kept,
                    store.boxes[ks], ids[ks], store.level_of[ks], covers, self.dimension, met))
        self._store = store
        self.levels = tuple(StoredPieces(store, level, self.world)
                            for level in range(self.num_levels))

    @classmethod
    def from_leaves(cls, levels, ratios=(), domain=None, world=None):
        """Makes a hierarchy from its leaves alone, adding the coarser boxes under them.

        Many block-structured codes (Athena++ and other codes whose blocks are an
        octree's) keep only the leaves: a refined block is replaced by its
        children, and nothing coarser lies under them. VTK holds such data as
        ``vtkNonOverlappingAMR``. This completes one: from the finest level down,
        each level gets the boxes of the next finer level, coarsened, where it
        holds none, so the result is an ordinary, properly nested hierarchy that
        every algorithm takes.

        - Where the leaves are an octree's blocks (all of one size ``n`` at
          multiples of ``n``), an added box is one parent block of ``n`` cells.
          Otherwise the coarsened boxes are joined where two share a whole face.
        - An added box's cells are all marked ``REFINEDCELL``. Its values are the
          finer data's: a floating-point cell the volume-weighted mean, an extensive
          cell field's (``Field.kind.extent``) sum, any other integer cell (a
          label) the fine cell's at its low corner, and a point the fine point's
          at its location. The leaves' values are not changed.
        - A level's boxes (each rank's) are those given, in their order, then those added.
          ``added(level)`` tells them apart. An added box has no sets or global ids.
        - Over ranks, each gives its own leaves. An added box is on the rank of its
          first child in the finer level's global order, and on that child's device.

        Parameters
        ----------
        levels : sequence of PartitionedDataSet or sequence of list of DataSet
            The leaves of each level, coarsest first; a level may have none. All
            have the same fields, on points or cells. They are left as they are:
            the hierarchy's fields are copies, in one array per device.
        ratios, domain, world
            As the constructor's. By default the domain is the bounding box of
            level 0's boxes, the added ones included.

        Returns
        -------
        AMRDataSet
            The completed hierarchy; as the constructor gives it if nothing is
            missing.

        Raises
        ------
        ValueError
            As the constructor; or if a box, coarsened, lies partly on a box of the
            coarser level, or boxes cover only part of a coarser cell no box
            holds; if a box is neither an axis-aligned image nor a rectilinear grid; if
            the levels' lattices are not the ratio apart; or if the boxes' fields
            differ, or one is an extensive point field.
        TypeError
            As the constructor; or if a field is not on points or cells.
        """
        from tack.dataset._amr_leaves import complete

        levels = list(levels)
        if not levels:
            raise ValueError("an AMRDataSet has at least one level")
        world = _world(levels, world)
        return complete(cls, [list(lvl) for lvl in levels], ratios, domain, world)

    @classmethod
    def from_arrays(cls, boxes, fields, spacing, origin=(0.0, 0.0, 0.0), ratios=(), *,
                    domain=None, leaves=False, units=None, kinds=None, unit=None, time=None,
                    time_unit=None, dtype=None, device=None, world=None):
        """Makes a hierarchy of images from its boxes' indices and one array for each field.

        For a reader or a simulation that has its data in arrays: no ``DataSet`` is
        made for a box until it is asked for (``amr.levels[l][k]``, or iterating), so
        tens of thousands of boxes cost little.

        A field's array holds every box's values end to end, level 0's boxes first, each
        level's in the order of ``boxes``. Within a box, x runs fastest. So an array of
        blocks of one size, of shape ``(blocks, nz, ny, nx)``, is taken as it is.

        Parameters
        ----------
        boxes : sequence of array_like of int
            Each level's ``(n, 2, d)`` cell-index boxes ``[lo, hi)``, coarsest level
            first, or ``(n, 2, 3)`` with ``[0, 1)`` on the axes there are not, as
            ``boxes(level)`` gives them; this rank's. A level may have none.
        fields : mapping of str to tack.Array
            The fields: by name on cells, or by ``(name, space)``, with
            ``td.Constant`` for cells and ``td.H1`` for points. A stored array of any
            shape is shared, not copied. An implicit or structure-of-arrays one is
            copied into one buffer.
        spacing : float or sequence of float
            Level 0's cell size along each axis: as many numbers as the hierarchy has
            dimensions. A finer level's is this over the ratios.
        origin : sequence of float, optional
            Where every level's index 0 is (default zero). It becomes the boxes'
            ``origin``, kept in double precision.
        ratios, domain, world
            As the constructor's. Over ranks each gives its own boxes and arrays; one
            without boxes gives empty arrays of the same types.
        leaves : bool, optional
            Whether the boxes are leaves alone, to be completed as ``from_leaves``
            completes them (default false). If boxes are added, the fields are copied to
            make room for theirs.
        units : dict, optional
            Each field's unit, or units by component, by its key in ``fields`` or name.
        kinds : dict, optional
            Each field's ``Kind``, or a registered name, by its key or name.
        unit : str or sequence of str or None, optional
            Coordinate units in x, y, z order, or one shared unit.
        time, time_unit : float and str, optional
            When the data are, as a ``DataSet``'s.
        dtype : tack.ScalarType, optional
            Type of the positions; by default the default float type.
        device : str or tack.Device, optional
            Where the hierarchy is; by default the fields' device, or the default device
            without fields.

        Returns
        -------
        AMRDataSet
            The hierarchy.

        Raises
        ------
        ValueError
            As the constructor; or if a box has no cells, an array does not hold a
            value for each cell or point of this rank's boxes, the arrays are on two
            devices, or the ranks do not give the same fields, spacing and ratios. With
            ``leaves``, as ``from_leaves``.
        TypeError
            If a field is not a Tack array, or is in another space than ``td.Constant``
            and ``td.H1``; or if the device has no arrays of ``dtype``.
        KeyError
            If ``units`` or ``kinds`` names a field not given.
        """
        from tack.dataset._amr_arrays import build

        return build(cls, boxes, fields, spacing, origin, ratios, domain, leaves,
                     _world((), world), units, kinds, unit, time, time_unit, dtype, device)

    def added(self, level):
        """Says which of a level's boxes ``from_leaves`` added (or ``from_arrays``, of leaves).

        Parameters
        ----------
        level : int
            The level.

        Returns
        -------
        numpy.ndarray
            A boolean per box of ``boxes(level)``: true for the boxes added under
            the leaves, all false in a hierarchy given whole.
        """
        return self._added[level].copy()

    def _indices(self, given):
        """This rank's cell-index boxes of each level, of the ``DataSet``s ``given``."""
        return [np.array([_box(piece, self.dimension) for piece in pieces],
                         np.int64).reshape(-1, 2, 3) for pieces in given]

    def _gather(self, given):
        """Every rank's boxes of each level (``_boxes``) and where this rank's start
        (``_first``), from this rank's (``given``); gives each level's count of boxes a
        rank."""
        self._boxes, self._first, counts = [], [], []
        for mine in given:
            every = self.world._allgather(mine)
            counts.append([len(part) for part in every])
            self._first.append(int(sum(counts[-1][:self.world.rank])))
            self._boxes.append(np.concatenate(every).reshape(-1, 2, 3))
        return counts

    @classmethod
    def _grown(cls, base, levels, extents, layers, fills, store=None):
        """A hierarchy of ``base``'s boxes grown by ghost layers: ``levels`` the grown
        boxes (marks made), or none and ``store`` their table (``_box_store``),
        ``extents`` their cell-index boxes, ``fills`` what refreshes their ghosts."""
        out = cls.__new__(cls)
        out.world, out.dimension, out.ratios = base.world, base.dimension, base.ratios
        out._boxes, out._first, out.domain = base._boxes, base._first, base.domain
        out._mixed_axis_units = base._mixed_axis_units
        out._extents, out.layers, out._fills = extents, layers, fills
        out._added = base._added
        out._image_lattice = base._image_lattice
        if store is not None:
            from tack.dataset._box_store import StoredPieces

            out._store = store
            out.levels = tuple(StoredPieces(store, level, base.world)
                               for level in range(out.num_levels))
            return out
        out.levels = tuple(PartitionedDataSet(pieces, base.world) for pieces in levels)
        return out

    def level_domain(self, level):
        """Gives the domain refined to a level.

        Parameters
        ----------
        level : int
            The level.

        Returns
        -------
        tuple of numpy.ndarray
            ``domain``'s cell-index box ``(lo, hi)`` on that level.
        """
        scale = np.ones(3, np.int64)
        for r in self.ratios[:level]:
            scale *= np.asarray(r, np.int64)
        lo, hi = (np.asarray(c, np.int64) for c in self.domain)
        return lo * scale, hi * scale

    # -- what it holds ---------------------------------------------------

    @property
    def num_levels(self):
        return len(self._boxes)

    def boxes(self, level):
        """Gives every rank's boxes of a level.

        Parameters
        ----------
        level : int
            The level.

        Returns
        -------
        numpy.ndarray
            An ``(n, 2, 3)`` integer array of cell-index boxes ``[lo, hi)``, in
            order of global index: rank 0's first, each rank's in the order given.
            Axes a box does not have are ``[0, 1)``.
        """
        return self._boxes[level].copy()

    def __iter__(self):
        for level, pieces in enumerate(self.levels):
            for piece in pieces:
                yield level, piece

    def __repr__(self):
        counts = [len(self._boxes[level]) for level in range(self.num_levels)]
        store = self.__dict__.get("_store")
        edited = store is not None and not store.intact()
        return (f"AMRDataSet({self.num_levels} levels, boxes {counts}"
                f"{', read box by box since one was edited' if edited else ''})")

    def box_set(self, fields=None, level=None, level_field=False, refined=False,
                layers=0):
        """Gives this rank's boxes as one ``DataSet`` (``tack.dataset.box_set``).

        Every box's cells and points lie end to end, with the fields and marks
        joined and refined and hidden cells masked. The filters that take a
        hierarchy (``box_set.FILTERS``) run over it; any filter runs over it as
        over a dataset, and ``with_field`` puts a field of it back on the boxes.

        Parameters
        ----------
        fields : sequence of str, optional
            The fields to join; all by default.
        level : int, optional
            One level, whose boxes alone are taken; all by default.
        level_field : bool, optional
            Whether to add each cell's level as a cell field ``level``. Default
            false.
        refined : bool, optional
            With ``level``, whether to leave that level's refined cells unmasked.
            Default false.
        layers : int, optional
            Ghost cells to grow every box by, as ``ghost_cells(self, layers)``
            grows them (default 0); with any, every level is taken, without
            ``level_field`` or ``refined``.

        Returns
        -------
        DataSet
            The box set.

        Raises
        ------
        NotImplementedError
            If the boxes are not axis-aligned images, a rank's boxes are not
            all on one device, a field asked for is not on cells or points, or
            ``layers`` is given with ``level``, ``level_field`` or
            ``refined``.
        ValueError
            If ``level`` is not a level, ``refined`` is given without ``level``,
            or a field differs between boxes.
        KeyError
            If a field asked for is not in every box.
        """
        from tack.dataset.box_set import box_set

        if layers:
            # Prototype: the box set of ghost_cells(self, layers), made as one dataset.
            if level is not None or level_field or refined:
                raise NotImplementedError("a grown box set takes every level, no "
                                          "level_field or refined")
            from tack.dataset.algorithms.amr_ghosts import amr_ghost_box_set

            return amr_ghost_box_set(self, int(layers), fields)
        return box_set(self, fields, level, level_field, refined)

    def with_field(self, name, field):
        """Gives this hierarchy with a field of its box set added to every box.

        Each box's share is a view of the field's values, so nothing is copied.
        The boxes keep everything else; the hierarchy's marks and tables are
        shared.

        Parameters
        ----------
        name : str
            The field's name in the boxes.
        field : Field
            A field on the hierarchy's box set (``box_set()``, every level), on
            cells or points, as ``magnitude`` or ``cell_centers`` of the hierarchy
            give one.

        Returns
        -------
        AMRDataSet
            The hierarchy with the field.

        Raises
        ------
        ValueError
            If the field is not on this hierarchy's box set.
        NotImplementedError
            If the field is not on cells or points.
        """
        from tack.dataset._box_store import StoredPieces, store_of
        from tack.dataset.box_set import _parts
        from tack.dataset.dataset import DataSet, Field
        from tack.dataset.sets import Sets
        from tack.dataset.spaces import H1, Constant, Values

        topology = _parts(self)[0]
        if field.space.topology is not topology:
            raise ValueError("with_field takes a field on this hierarchy's box set, every "
                             "level (amr.box_set()), as a filter of the hierarchy gives it")
        space = field.space
        if isinstance(space, Values):
            on = space.on
        elif isinstance(space, Constant):
            on = "cells"
        elif isinstance(space, H1) and space.order == 1:
            on = "points"
        else:
            raise NotImplementedError(f"with_field takes a field on cells or points, not "
                                      f"in {type(space).__name__}")
        if on not in ("cells", "points"):
            raise NotImplementedError(f"with_field takes a field on cells or points, not "
                                      f"on {on}")
        # From the boxes' sizes on the host: reading the set's starts from the device
        # waits for every launch queued before (on a GPU, the filter that made the
        # field), which is not with_field's to wait for.
        live = np.arange(3) < self.dimension
        sizes = (np.prod(topology.box_cells, axis=1) if on == "cells" else
                 np.prod(np.where(live, topology.box_cells + 1, 1), axis=1))
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
        values = field.values
        out = AMRDataSet.__new__(AMRDataSet)
        out.__dict__.update({k: v for k, v in self.__dict__.items()
                             if not k.startswith(("_box_set", "_advection", "_probe", "_store"))})
        # The same boxes make the same set; what a rank without boxes knows of the
        # fields gains this one.
        parts = _parts(self)
        entry = (name, on, arrays.dtype_of(values), arrays.width_of(values), field.unit,
                 on if isinstance(space, Values) else None)
        # Every field of that name is replaced, as on the boxes.
        schema = [e for e in parts[5] if e[0] != name]
        out._box_set_parts = {None: (*parts[:5], [*schema, entry])}
        store = store_of(self)
        if (store is not None and store.part() is not None
                and type(values) is tack.Array and values.layout == "aos" and values.ndim == 1
                and field.gradient is None):
            out._store = store.with_field(name, field, on, values)
            out.levels = tuple(StoredPieces(out._store, level, self.world)
                               for level in range(self.num_levels))
            return out
        levels = [[] for _ in range(self.num_levels)]
        for k, (level, box) in enumerate(self):
            count = box.num_cells if on == "cells" else box.num_points
            start = int(starts[k])
            if isinstance(space, Values):
                target = Values(box, on)
            else:
                target = Constant(box) if on == "cells" else H1(box)
            share = Field._assembled(target, values[start:start + count], field.unit)
            # Every field of that name goes, whatever its space: the new one is the
            # name's (a point field replaced by a cell field leaves none on points).
            kept = [(n, f) for n, f in box.fields.entries() if n != name]
            made = DataSet._assembled(box.topology, box.geometry, [*kept, (name, share)],
                                      box.ghosts, box.global_ids, box.origin, box.time,
                                      box.time_unit)
            # A copy: a set added to the new box is not on the old one.
            made._sets = Sets(box.topology, box._sets)
            levels[level].append(made)
        out.levels = tuple(PartitionedDataSet(pieces, self.world) for pieces in levels)
        return out

    def release_search(self):
        """Frees the search structures filters keep on the hierarchy.

        - ``probe``, ``advect`` and ``streamlines`` find cells through every level's
          lattice, a search the first of them makes. Over MPI ranks, ``advect`` and
          ``streamlines`` also keep every rank's boxes' tables, the layout of their
          halo (a few MB for AMR-Wind's 15,598 boxes) and, while the velocity is
          unchanged, the halo's values received for it (no larger than the data).
        - The filters that look boxes up (``ghost_cells``, ``contour``,
          ``average_down``, ``extract_surface``, ``project`` and others) keep a table
          of every rank's boxes, one a device (about 2 MB a rank for AMR-Wind).

        ``tack.memory_info`` counts them. The next such call makes them again. Over
        ranks, a rank may release them alone. ``project``'s tables of the faces
        between boxes, made by every rank together, stay, with the table of boxes
        they read.

        Returns
        -------
        AMRDataSet
            This hierarchy.
        """
        for name in ("_lattice_search", "_box_tables", "_advection_boxes",
                     "_advection_layout", "_advection_speeds", "_advection_values"):
            self.__dict__.pop(name, None)
        return self

    # -- what filters see ------------------------------------------------

    def _check_call(self, name):
        """Refuse a filter that does not take a hierarchy (``on_inputs_device`` asks),
        by its name, saying which do and what to do instead."""
        from tack.dataset import units
        from tack.dataset.box_set import FILTERS

        if name not in FILTERS:
            raise TypeError(_refused(f"{name}()"))
        units.check_geometry(name, self._mixed_axis_units)

    _DATASET_ONLY = frozenset(("fields", "topology", "geometry", "ghosts", "num_cells",
                               "num_points", "origin", "id_dtype", "dtype", "sets",
                               "positions", "unit", "time", "time_unit"))

    def __getattr__(self, name):
        # What a dataset has and a hierarchy does not: a filter that reached for it
        # does not take one (filters outside on_inputs_device, which asks first).
        if name in AMRDataSet._DATASET_ONLY:
            raise AttributeError(_refused("This") + f" (it asked for .{name})")
        raise AttributeError(f"'AMRDataSet' object has no attribute {name!r}")

    def _as_pieces(self):
        """This rank's boxes of every level, as one ``PartitionedDataSet``: what a
        reduction over the hierarchy reduces, each box's marks saying what it
        owns."""
        from tack.dataset._box_store import EveryStored, store_of

        store = store_of(self)
        if store is not None:
            return EveryStored(store, self.world)
        return PartitionedDataSet([box for _, box in self], self.world)

    # -- checks ----------------------------------------------------------

    def _dimension(self, given):
        from tack.dataset.partitioned import agree

        def mine():                         # refused on every rank, not only this one
            for level, pieces in enumerate(given):
                for k, piece in enumerate(pieces):
                    if not isinstance(piece, DataSet) or \
                            not isinstance(piece.topology, StructuredTopology):
                        raise TypeError(f"box {k} of level {level} is not a dataset of a "
                                        f"StructuredTopology")
            return sorted({len(piece.topology.point_dims) for pieces in given
                           for piece in pieces})

        every = set().union(*agree(self.world, mine))
        if len(every) > 1:
            raise ValueError(f"an AMRDataSet's boxes are of one dimension, not "
                             f"{sorted(every)}")
        if not every:
            raise ValueError("an AMRDataSet needs a box somewhere")
        return every.pop()

    def _ratios(self, ratios, count):
        ratios = list(ratios)
        if len(ratios) == count:            # VTK gives the finest level one too
            ratios = ratios[:-1]
        if len(ratios) != count - 1:
            raise ValueError(f"{count} levels take {count - 1} refinement ratios, not "
                             f"{len(ratios)}")
        out = []
        for r in ratios:
            values = np.atleast_1d(np.asarray(r))
            if values.size == 1:
                values = np.full(self.dimension, values[0])
            elif values.size == 3 and (values[self.dimension:] == 1).all():
                values = values[:self.dimension]      # as ``ratios`` gives them back
            if values.size != self.dimension or values.dtype.kind not in "iu" or \
                    (values < 1).any():
                raise ValueError(f"a refinement ratio is a whole number of at least 1, or "
                                 f"one per axis ({self.dimension}), not {r!r}")
            out.append(tuple(int(v) for v in values) + (1,) * (3 - self.dimension))
        return tuple(out)

    def _domain(self, domain):
        level0 = self._boxes[0]
        if domain is None:
            return (tuple(int(v) for v in level0[:, 0].min(axis=0)),
                    tuple(int(v) for v in level0[:, 1].max(axis=0)))
        lo, hi = (np.asarray(corner, np.int64) for corner in domain)
        lo = np.concatenate([lo, np.zeros(3 - lo.size, np.int64)])
        hi = np.concatenate([hi, np.ones(3 - hi.size, np.int64)])
        if (level0[:, 0] < lo).any() or (level0[:, 1] > hi).any():
            raise ValueError(f"level 0's boxes reach outside the domain {domain!r}")
        return tuple(int(v) for v in lo), tuple(int(v) for v in hi)

    def _check(self, given, store=None, nested=False):
        """Refuse boxes that make no hierarchy: ``given``, this rank's of each level; of
        a ``store``, the leaves its boxes were made from, if any. ``nested``: they are
        known to nest."""
        from tack.dataset import units
        from tack.dataset.partitioned import agree

        # The boxes' units and times: a table's have one of each.
        said = ({(piece.unit, piece.time, piece.time_unit) for pieces in given for piece in pieces}
                if store is None else
                {tuple(store.frame[k] for k in ("unit", "time", "time_unit"))})

        def mine():                         # refused on every rank, not only this one
            for level, pieces in enumerate(given):
                for k, piece in enumerate(pieces):
                    marks = piece.ghosts
                    if marks is not None and marks.cells is not None and \
                            (marks.cells.numpy() & Ghosts.DUPLICATECELL).any():
                        raise ValueError(f"box {k} of level {level} has ghost cells "
                                         "(DUPLICATECELL): give the boxes without them")
            return sorted({unit for unit, _, _ in said}, key=repr)

        spatial = agree(self.world, mine)
        labels = [unit for part in spatial for unit in part]
        units.common("an AMRDataSet's boxes' geometry", labels)
        self._mixed_axis_units = next((u for u in labels if isinstance(u, tuple)), None)
        _one_time("an AMRDataSet's boxes", [t for part in self.world._allgather(
            sorted({(time, unit) for _, time, unit in said}, key=repr)) for t in part])
        if not nested:
            device = (next((pieces[0].device for pieces in given if pieces), None)
                      if store is None else store.devices[0])
            with device if device is not None else contextlib.nullcontext():
                self._check_nesting()
        # Keep level zero's world lattice on every rank, including those that
        # own only fine boxes or no boxes. VTK can then convert a rank locally.
        self._image_lattice = None
        for level, pieces in enumerate(given):
            if store is None:
                mine = [found for found in (_lattice(piece, 3) for piece in pieces)
                        if found is not None]
                mine = np.array(mine, np.float64).reshape(-1, 2, 3)
            else:
                at = slice(*store.level_starts[level:level + 2])
                offset = np.zeros((at.stop - at.start, 3))
                offset[:, :self.dimension] = store.boxes[at, 0, :self.dimension]
                spacing = store.spacing[at]
                corner = store.corners[at] + np.asarray(store.frame["origin"], np.float64)
                mine = np.stack([spacing, corner - offset * spacing], axis=1)
            lattices = np.concatenate(self.world._allgather(mine))
            if level == 0 and len(lattices):
                self._image_lattice = (lattices[0, 0], lattices[0, 1])
            if len(lattices) != len(self._boxes[level]):
                self._image_lattice = None
            if len(lattices) < 2:
                continue
            spacings = lattices[:, 0, :self.dimension]
            origins = lattices[:, 1, :self.dimension]
            ref_spacing, ref_origin = spacings[0], origins[0]
            tolerance = 1e-6 * float(np.max(np.abs(ref_spacing)))
            # ``np.allclose`` of each against the first, every box at once.
            same = (np.abs(spacings - ref_spacing) <= 1e-9 * np.abs(ref_spacing)).all(axis=1) \
                & (np.abs(origins - ref_origin) <= tolerance).all(axis=1)
            if not same.all():
                k = int(np.flatnonzero(~same)[0])
                spacing, origin = spacings[k], origins[k]
                raise ValueError(
                    f"the image boxes of level {level} are not on one lattice: spacing "
                    f"{tuple(spacing)} and origin {tuple(origin)} against "
                    f"{tuple(ref_spacing)} and {tuple(ref_origin)} (VTK's model: one "
                    "spacing per level and one origin)")

    def _check_overlaps(self):
        """Refuse boxes of a level that overlap (`_check_nesting`)."""
        d = self.dimension
        for level, boxes in enumerate(self._boxes):
            found = _box_pairs.pairs(boxes, boxes, d, closed=False, distinct=True)
            if found.count:
                i, j = found.first.numpy(), found.second.numpy()
                lower = i < j
                k = np.lexsort((j[lower], i[lower]))[0]
                a, b = int(i[lower][k]), int(j[lower][k])
                raise ValueError(f"boxes {a} and {b} of level {level} overlap: {_text(boxes[a])} "
                                 f"and {_text(boxes[b])}")

    def _check_nesting(self):
        """Refuse boxes of a level that overlap, and a box that, coarsened, is not
        within the coarser level's boxes: on the current device, from the pairs of
        boxes that meet (`_box_pairs`); only a count comes back, and the pairs only
        to name what is refused."""
        d = self.dimension
        self._check_overlaps()
        for level in range(1, self.num_levels):
            ratio = np.asarray(self.ratios[level - 1], np.int64)
            fine = self._boxes[level]
            coarsened = np.stack([fine[:, 0] // ratio, -(-fine[:, 1] // ratio)], 1)
            found = _box_pairs.pairs(coarsened, self._boxes[level - 1], d, closed=False)
            covered = tack.zeros(len(fine), tack.i64)
            if found.count:
                volumes = tack.empty(found.count, tack.i64)
                _met_volumes(found.first, found.second, found.lo, found.hi, found.blo,
                             found.bhi, volumes)
                segment_reduce(volumes, found.offsets, out=covered)
            short = tack.empty(len(fine), tack.i64)
            _short_boxes(covered, found.lo, found.hi, short)
            if exclusive_scan(short, tack.empty(len(fine), tack.i64), len(fine)):
                k = int(np.flatnonzero(short.numpy())[0])
                raise ValueError(f"box {k} of level {level} ({_text(fine[k])}) is not within "
                                 f"level {level - 1}'s boxes when coarsened by "
                                 f"{tuple(ratio[:d])}: the hierarchy is not properly nested")

    # -- the marks -------------------------------------------------------

    def _covers(self, level):
        """What marks the boxes of ``level``: ``[(bit, kind, boxes, closed, lower)]``,
        ``bit`` set on the cells or points (``kind``) where a box meets one of
        ``boxes`` (host ``(n, 2, 3)``; sharing a point where ``closed``; with
        ``lower``, only one of lower global index). ``REFINEDCELL`` where a child
        box, coarsened, covers cells; ``REFINEDPOINT`` where a child has a point at
        a point's location; ``DUPLICATEPOINT`` on the faces, edges and corners a
        sibling of lower global index shares. Where the children start and end on
        the ratio's multiples, the first two have one array of boxes."""
        out = []
        if level + 1 < self.num_levels:
            ratio = np.asarray(self.ratios[level], np.int64)
            children = self._boxes[level + 1]
            covered = np.stack([children[:, 0] // ratio, -(-children[:, 1] // ratio)], 1)
            inside = np.stack([-(-children[:, 0] // ratio), children[:, 1] // ratio], 1)
            out.append((Ghosts.REFINEDCELL, "cells", covered, False, False))
            out.append((Ghosts.REFINEDPOINT, "points",
                        covered if np.array_equal(covered, inside) else inside, True, False))
        out.append((Ghosts.DUPLICATEPOINT, "points", self._boxes[level], True, True))
        return out


@tack.kernel
def _met_volumes(first, second, lo, hi, blo, bhi, out):
    # The cells two boxes share, three axes (a box has extent 1 on axes it lacks).
    for p in range(first.shape[0]):
        i = first[p]
        j = second[p]
        v = tack.i64(1)
        for a in range(3):
            v *= min(hi[i, a], bhi[j, a]) - max(lo[i, a], blo[j, a])
        out[p] = v


@tack.kernel
def _short_boxes(covered, lo, hi, short):
    for k in range(covered.shape[0]):
        v = (hi[k, 0] - lo[k, 0]) * (hi[k, 1] - lo[k, 1]) * (hi[k, 2] - lo[k, 2])
        short[k] = 1 if covered[k] != v else 0


@tack.kernel
def _kept_bits(source, mask, out):
    for i in range(out.shape[0]):
        out[i] = source[i] & mask


@tack.kernel
def _mark_rows(rows, count, offsets, table, bit, marks):
    # One thread a row of a part: offsets[p] the first row of part p (count of
    # them, offsets[count] == rows); table[p] its box's first mark in ``marks``,
    # the box's row and plane strides, the part's start (x, y, z) in the box and
    # its extent along x and y. Parts of a launch may share points (two children
    # meeting on a face): both store the same byte, since a launch sets one bit.
    for r in range(rows):
        a = 0
        b = count - 1
        while a < b:
            m = (a + b + 1) // 2
            if offsets[m] <= r:
                a = m
            else:
                b = m - 1
        local = r - offsets[a]
        y = local % table[a, 7]
        z = local // table[a, 7]
        at = table[a, 0] + (table[a, 5] + z) * table[a, 2] + (table[a, 4] + y) * table[a, 1] + \
            table[a, 3]
        for x in range(table[a, 6]):
            marks[at + x] = marks[at + x] | bit


@tack.kernel
def _mark_parts(count, offsets, table, bit, marks):
    # As _mark_rows, one thread a part: no search for each row's part.
    for a in range(count):
        for r in range(offsets[a + 1] - offsets[a]):
            y = r % table[a, 7]
            z = r // table[a, 7]
            at = table[a, 0] + (table[a, 5] + z) * table[a, 2] + \
                (table[a, 4] + y) * table[a, 1] + table[a, 3]
            for x in range(table[a, 6]):
                marks[at + x] = marks[at + x] | bit


@tack.func
def _part_along(lo, hi, blo, bhi, i, j, a, d, closed):
    """Along axis ``a``: box ``i``'s marks' extent, and the start (relative to the
    box) and extent of where box ``j`` meets it; one mark on axes past ``d``."""
    extent = tack.i64(1)
    start = tack.i64(0)
    size = tack.i64(1)
    if a < d:
        low = max(lo[i, a], blo[j, a])
        extent = hi[i, a] - lo[i, a] + closed
        start = low - lo[i, a]
        size = max(min(hi[i, a], bhi[j, a]) - low + closed, 0)
    return extent, start, size


#: `_mark` launches by part where no part has more than one in this many of the rows.
_PARTS_A_ROW = 64


@tack.kernel
def _part_rows(first, second, lo, hi, blo, bhi, d, closed, lower, ids, starts, table, rows):
    # Pair p's row of the table _mark_rows reads, and its number of rows; none
    # where ``lower`` and the other box's global index is not below this one's.
    for p in range(first.shape[0]):
        i = first[p]
        j = second[p]
        e0, x0, n0 = _part_along(lo, hi, blo, bhi, i, j, 0, d, closed)
        e1, x1, n1 = _part_along(lo, hi, blo, bhi, i, j, 1, d, closed)
        e2, x2, n2 = _part_along(lo, hi, blo, bhi, i, j, 2, d, closed)
        table[p, 0] = starts[i]
        table[p, 1] = e0
        table[p, 2] = e0 * e1
        table[p, 3] = x0
        table[p, 4] = x1
        table[p, 5] = x2
        table[p, 6] = n0
        table[p, 7] = n1
        r = n1 * n2
        if n0 == 0 or (lower != 0 and j >= ids[i]):
            r = 0
        rows[p] = r


def _mark(marks, bit, found, d, closed, lower, ids, starts):
    """Set ``bit`` in ``marks`` where the boxes of the pairs ``found`` (``Pairs``)
    meet, relative to the first box, whose marks start at ``starts[i]``
    (``ids[i]`` its global index for ``lower``)."""
    count = found.count
    if not count:
        return
    table = tack.empty((count, 8), tack.i64)
    offsets = tack.empty(count + 1, tack.i64)
    _part_rows(found.first, found.second, found.lo, found.hi, found.blo, found.bhi, d,
               int(closed), int(lower), ids, starts, table, offsets)
    # On the CPU a thread takes whole parts, unless one holds much of the rows.
    most = None if marks.device.type != "cpu" else int(offsets.numpy()[:count].max())
    rows = exclusive_scan(offsets, offsets, count, close=True)
    if rows and most is not None and most * _PARTS_A_ROW <= rows:
        _mark_parts(count, offsets, table, int(bit), marks)
    elif rows:
        _mark_rows(rows, count, offsets, table, int(bit), marks)


def _with_marks(amr, levels, own=False):
    """``levels``' boxes (this rank's, per level) with their marks, made on their
    devices (`_device_marks`), each box's a view of its device's. With ``own``, the
    boxes themselves get their marks, not copies of them."""
    d = amr.dimension
    every = [box for pieces in levels for box in pieces]
    mine = [amr._boxes[level][amr._first[level]:amr._first[level] + len(pieces)]
            for level, pieces in enumerate(levels)]
    extents = np.concatenate(mine).reshape(-1, 2, 3)
    ids = np.concatenate([amr._first[level] + np.arange(len(pieces), dtype=np.int64)
                          for level, pieces in enumerate(levels)])
    level_of = np.repeat(np.arange(len(levels)), [len(pieces) for pieces in levels])
    cells = np.ones((len(every), 3), np.int64)
    cells[:, :d] = extents[:, 1, :d] - extents[:, 0, :d]
    points = cells.copy()
    points[:, :d] += 1
    dims = {"cells": cells, "points": points}
    covers = [amr._covers(level) for level in range(len(levels))]
    ghosts = [None] * len(every)
    for device, ks in _by_device(every):
        ks = np.asarray(ks, np.int64)
        views, met = {}, {}
        for kind in ("cells", "points"):
            starts = np.concatenate([[0], np.cumsum(dims[kind][ks].prod(axis=1))]).astype(np.int64)
            given = [getattr(every[k].ghosts, kind, None) for k in ks]
            views[kind] = _device_marks(device, kind, starts, given, extents[ks], ids[ks],
                                        level_of[ks], covers, d, met)._row_views(starts)
        for i, k in enumerate(ks):
            # Made here, a view a box of its size on its device: unchecked.
            ghosts[k] = Ghosts._assembled(views["cells"][i], views["points"][i])
    out, k = [], 0
    for pieces in levels:
        level = []
        for piece in pieces:
            if own:
                piece._ghosts, piece._ghosts_lost = ghosts[k], False
            else:
                piece = piece._with_ghosts(ghosts[k], check=False)
            level.append(piece)
            k += 1
        out.append(level)
    return out


#: The bits of the marks given that a hierarchy keeps; it makes the others itself.
_KEPT = {"cells": 0xFF & ~Ghosts.REFINEDCELL,
         "points": 0xFF & ~(Ghosts.REFINEDPOINT | Ghosts.DUPLICATEPOINT)}


def _device_marks(device, kind, starts, given, extents, ids, level_of, covers, d, met):
    """The marks of ``kind`` of a device's boxes (``extents``, their ``ids`` in their
    levels, ``level_of``), the levels in order, in one array: box ``i``'s from
    ``starts[i]``. The ``given`` marks' other bits are kept (one launch where they are
    one stretch of an array, as a hierarchy's are; None where no box has any). Where boxes meet is found on the
    device (`_box_pairs`), and each kind of mark (``covers``, a level's `_covers`) is
    set by one launch a level (`_mark_rows`), whatever the number of boxes. Only the
    box lists are on the host. ``met``: a dict of the device's, where the pairs of
    boxes that two kinds of mark use wait for the second."""
    with device:
        whole = _kept(given, np.diff(starts), _KEPT[kind])
        for level, marks in enumerate(covers):
            here = np.flatnonzero(level_of == level)
            if not len(here):
                continue
            level_ids = tack.array(ids[here])
            level_starts = tack.array(starts[here])
            for bit, what, boxes, closed, lower in marks:
                if what != kind:
                    continue
                # Boxes that share a point (closed) are among them those that share
                # cells; a pair without any marks none.
                twice = sum(other is boxes for _, _, other, _, _ in marks) > 1
                found = met.pop(level, None) if twice else None
                if found is None:
                    found = _box_pairs.pairs(extents[here], boxes, d, closed or twice)
                    if twice:
                        met[level] = found
                _mark(whole, bit, found, d, closed, lower, level_ids, level_starts)
    return whole


def _kept(given, counts, mask):
    """The marks ``given`` (each box's, or None) end to end in one new array on the
    current device, with only the bits of ``mask``; zeros for a box without
    (``counts`` its marks' number), and for all where ``given`` is None. ``given`` may be
    that one array already."""
    n = int(np.sum(counts))
    if given is None:
        return tack.zeros(n, tack.u8)
    one = isinstance(given, tack.Array)
    if n and (one or all(g is not None for g in given)):
        joined = given if one else arrays._joined_view(given)
        if joined is not None:
            whole = tack.empty(n, tack.u8)
            _kept_bits(joined, mask, whole)
            return whole
    whole = tack.zeros(n, tack.u8)
    start = 0
    for g, m in zip(given, counts):
        if g is not None and m:
            _kept_bits(g, mask, whole[start:start + m])
        start += int(m)
    return whole


def _box_bins(boxes, lo, hi, d, most=None):
    """Bins of a uniform grid over a level's cell-index box ``[lo, hi)``, each the
    boxes of ``boxes`` (``(n, 2, 3)``, ``[lo, hi)``) that meet it, closed, in index
    order: ``(size, dims, offsets, ids)``, a bin's cells along each axis (the
    largest box's), the bins along each axis, and bin ``b``'s boxes
    ``ids[offsets[b]:offsets[b + 1]]``. A bin is at least as large as any box, so
    a box meets at most two bins along an axis, and the bins reach one past the
    domain, so a closed box's upper corner has a bin. With ``most``, at most that
    many bins (or two along each axis): a bin's size doubles along the axis of
    the most bins until they are, so boxes far apart do not make a grid of empty
    bins between them."""
    n = len(boxes)
    size = np.ones(3, np.int64)
    if n:
        size[:d] = np.maximum((boxes[:, 1, :d] - boxes[:, 0, :d]).max(axis=0), 1)
    dims = np.ones(3, np.int64)
    dims[:d] = (hi[:d] - lo[:d]) // size[:d] + 2
    while most is not None and int(np.prod(dims)) > most and (dims[:d] > 2).any():
        axis = int(np.argmax(dims[:d]))
        size[axis] *= 2
        dims[axis] = (hi[axis] - lo[axis]) // size[axis] + 2
    first = (boxes[:, 0, :] - lo) // size
    last = (boxes[:, 1, :] - lo) // size
    first[:, d:], last[:, d:] = 0, 0
    last = np.minimum(last, dims - 1)
    span = (last - first + 1).max(axis=0) if n else np.ones(3, np.int64)
    bins, ids = [], []
    for dz in range(int(span[2])):
        for dy in range(int(span[1])):
            for dx in range(int(span[0])):
                at = first + np.array([dx, dy, dz])
                ok = (at <= last).all(axis=1)
                bins.append(at[ok, 0] + dims[0] * (at[ok, 1] + dims[1] * at[ok, 2]))
                ids.append(np.flatnonzero(ok))
    bins = np.concatenate(bins) if bins else np.zeros(0, np.int64)
    ids = np.concatenate(ids) if ids else np.zeros(0, np.int64)
    count = int(np.prod(dims))
    if count * max(n, 1) < 2 ** 63:             # sorting one key a place is much faster
        ids = np.sort(bins * n + ids) % max(n, 1)
    else:
        ids = ids[np.lexsort((ids, bins))]
    offsets = np.concatenate([[0], np.cumsum(np.bincount(bins, minlength=count))])
    return size, dims, offsets, ids

def _box_device(piece):
    """A box's device: its marks' where it has them, as every box of a hierarchy
    does, else its topology's (a box's parts are on one device, checked when it
    was made); ``DataSet.device`` searches the dataset's parts, about 4 us a box."""
    from tack.runtime.dispatch import as_device

    ghosts = piece.ghosts
    marks = None if ghosts is None else (ghosts.cells if ghosts.cells is not None
                                         else ghosts.points)
    backend = marks._backend if marks is not None else piece.topology._device
    return as_device(backend) if backend is not None else piece.device


def _by_device(pieces):
    """``[(device, [k, ...])]``: the indices of ``pieces`` on each device
    (`_box_device`), in order."""
    groups = []
    for k, piece in enumerate(pieces):
        device = _box_device(piece)
        for d, ks in groups:
            if d == device:
                ks.append(k)
                break
        else:
            groups.append((device, [k]))
    return groups


def in_device_buffers(levels):
    """Put a hierarchy's fields in one array per device, in place: each box's values
    become a view (``array[i:j]``) of its device's array, the levels in order and
    each level's boxes in order, so a level's boxes (statistics) and a device's
    boxes of any run of levels (``_Fill``'s groups: ghost cells, ``average_down``)
    are one stretch of it, taken without a copy. One copy now; the marks
    ``AMRDataSet`` makes are laid out the same way (`_with_marks`). A field is taken
    where every box on the device has it, at the same place among its fields, in
    one kind of space, as a stored array of one element type; any other is left
    as it is. ``levels`` are lists of ``DataSet``s, as ``AMRDataSet`` takes them;
    returned for chaining."""
    import tack
    from tack.dataset.dataset import _same_space
    from tack.lang.array import Array

    every = [box for pieces in levels for box in pieces]
    for device, ks in _by_device(every):
        boxes = [every[k] for k in ks]
        entries = [box.fields.entries() for box in boxes]
        for i, (name, first) in enumerate(entries[0]):
            fields = []
            for listed in entries:
                if i >= len(listed):
                    break
                other_name, field = listed[i]
                values = field.values
                if (other_name != name or not _same_space(field.space, first.space)
                        or type(values) is not Array or values.ndim != 1
                        or values.dtype != first.values.dtype):
                    break
                fields.append(field)
            if len(fields) != len(boxes):
                continue
            with device:
                whole = tack.concat([f.values for f in fields])
            views = whole._row_views(list(itertools.accumulate(
                (f.values.shape[0] for f in fields), initial=0)))
            for field, view in zip(fields, views):
                field.values = view
    return levels


def _world(levels, world):
    """``world``, or by default the levels' own, or else this process."""
    if world is None:
        world = next((lvl.world for lvl in levels if isinstance(lvl, PartitionedDataSet)), None)
    if world is None:
        from tack.communication import World
        world = World()
    return world


def _box(piece, dimension):
    """A box's cell-index box in its level, three axes, ``[lo, hi)``."""
    topology = piece.topology
    lo = np.zeros(3, np.int64)
    hi = np.ones(3, np.int64)
    n = len(topology.point_dims)
    lo[:n] = topology.offset
    hi[:n] = np.asarray(topology.offset) + np.asarray(topology.point_dims) - 1
    return lo, hi


def _lattice(piece, dimension):
    """An image box's lattice, ``(spacing, origin)`` in world coordinates, where its
    level's index 0 is; None for other geometry. Oriented images are refused:
    an AMR image is axis-aligned, as VTK's are."""
    from tack.arrays import UniformCoordinates

    coordinates = piece.geometry.values
    if not isinstance(coordinates, UniformCoordinates):
        return None
    if coordinates.ORIENTED:
        raise ValueError("an AMR image box is axis-aligned: give it no direction matrix")
    spacing = np.asarray(coordinates._spacing, np.float64)[:dimension]
    offset = np.zeros(dimension)
    offset[:len(piece.topology.offset)] = piece.topology.offset
    corner = np.asarray(coordinates._origin, np.float64)[:dimension] + \
        np.asarray(piece.origin, np.float64)[:dimension]
    return spacing, corner - offset * spacing


def _text(box):
    return f"[{tuple(int(v) for v in box[0])}, {tuple(int(v) for v in box[1])})"

