# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A rank's boxes of an AMR hierarchy as ``probe`` and advection read them.

`rank_boxes` reads them from the hierarchy's table (`_box_store.BoxStore`) where it has
one whose boxes are on one device, making one box to stand for them all, and from the
boxes themselves otherwise. Both give the same values in the same order, so what a
rank tells the others does not depend on which it has."""

import numpy as np

from tack.dataset._box_store import store_of

__all__ = ["rank_boxes"]


def rank_boxes(amr):
    store = store_of(amr)
    return _Boxes(amr) if store is None or store.part() is None else _Stored(store)


class _Boxes:
    """Read from the boxes' ``DataSet``s."""

    def __init__(self, amr):
        placed = list(amr)
        self.boxes = [box for _, box in placed]
        #: Each box's level.
        self.level_of = np.asarray([level for level, _ in placed], np.int64)
        #: A box, for the frame, element type and units; None on a rank without boxes.
        self.first = self.boxes[0] if self.boxes else None

    def __len__(self):
        return len(self.boxes)

    def devices(self):
        from tack.dataset.amr import _box_device

        return {_box_device(box) for box in self.boxes}

    def images(self):
        """`_amr_probe._image_rows` of the boxes: None where they are not alike images."""
        from tack.dataset.algorithms._amr_probe import _image_rows

        return _image_rows(self.boxes)

    def num_cells(self):
        return int(sum(box.num_cells for box in self.boxes))

    def cell_marks(self):
        """The boxes' cells' marks, in order, as arrays to read end to end; None where a
        box has none."""
        if any(box.ghosts is None or box.ghosts.cells is None for box in self.boxes):
            return None
        return [box.ghosts.cells for box in self.boxes]

    def of_each(self, give):
        """``{give(box), ...}`` over the boxes."""
        return {give(box) for box in self.boxes}

    def values(self, name):
        """Field ``name``'s values, in order, as arrays to read end to end."""
        return [box.fields[name].values for box in self.boxes]


class _Stored:
    """Read from the table: every box is as the first, but for its image and values."""

    def __init__(self, store):
        self.store = store
        self.level_of = store.level_of
        self.first = store.box(0)

    def __len__(self):
        return len(self.store)

    def devices(self):
        return {self.store.devices[self.store.part()]}

    def images(self):
        return self.store.images()

    def num_cells(self):
        return int(self.store.cells.prod(axis=1).sum())

    def cell_marks(self):
        return [self.store.marks_of("cells")]

    def of_each(self, give):
        return {give(self.first)}

    def values(self, name):
        return [self.store.values(self.store.field(name))]
