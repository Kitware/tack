# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""What a kernel can call on a view, one class per kind of view: the source of the
reference's Kernel API pages.

A view's class is generated for each launch, and a method such as ``point_id`` has a
definition per kind of cell, so there is no one class in the code to document. These
classes hold the signatures and docstrings alone; nothing imports them at run time.
``docs/_ext/kernel_api.py`` makes the pages from them, and tack-dataset's
``test_kernel_api.py`` checks them against real views: a method is where its page says
it is, with these arguments, its example gives what it should, and a view's method that
is not here is listed there as not documented.

The paragraph after a method's summary starts "Available on" and is one of
``docs/_ext/kernel_api.py``'s ``SCOPES``.
"""


class Cells:
    """The view of a dataset's cells: a kernel's first parameter over a cell domain."""

    NUM_POINTS: int
    """The number of points of a cell with a shape."""

    NUM_FACES: int
    """The number of faces of a cell with a shape. A 2D cell's faces are its edges."""

    NUM_EDGES: int
    """The number of edges of a cell with a shape."""

    DIMENSION: int
    """The cell's dimension, 0 to 3. Every cell has it, with a shape or without."""

    # ── Ids and points ──────────────────────────────────────────────

    def entity_id(self, c):
        """Gives the cell's id in the whole dataset.

        Available on every cell.

        Use it to index an array with one value per cell. The loop variable itself is
        only the cell's place in this launch.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the view gives it.

        Returns
        -------
        int
            The cell's id.

        Examples
        --------
        Each cell's number of points:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                out[cells.entity_id(c)] = cells.NUM_POINTS
        ```
        """

    def point_id(self, c, j):
        """Gives the id of one of the cell's points.

        Available on every cell.

        Use it to index an array with one value per point. On a cell with a shape the
        points are in VTK's order. On a polyhedron, polygon or polyline each point comes
        once, in no order to rely on.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the view gives it.
        j : int
            The point's number in the cell, below ``NUM_POINTS``, or below
            ``num_points(c)`` on a cell without a shape.

        Returns
        -------
        int
            The point's id in the whole dataset.

        Examples
        --------
        The lowest point id of each cell:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                lowest = cells.point_id(c, 0)
                for j in range(1, cells.NUM_POINTS):
                    lowest = min(lowest, cells.point_id(c, j))
                out[cells.entity_id(c)] = lowest
        ```
        """

    def num_points(self, c):
        """Counts the cell's points.

        Available on polyhedra, polygons and polylines.

        A cell with a shape has the constant ``NUM_POINTS`` instead.

        Parameters
        ----------
        c : int
            The cell, as the loop over the view gives it.

        Returns
        -------
        int
            The number of distinct points.

        Examples
        --------
        Each cell's number of points:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                out[cells.entity_id(c)] = cells.num_points(c)
        ```
        """

    def line_num_points(self, c):
        """Counts the points along a polyline.

        Available on polylines.

        A point the line passes twice counts twice, where ``num_points`` counts it once.

        Parameters
        ----------
        c : int
            The cell, as the loop over the view gives it.

        Returns
        -------
        int
            The number of points along the line.

        Examples
        --------
        The number of segments of each polyline:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                out[cells.entity_id(c)] = cells.line_num_points(c) - 1
        ```
        """

    def line_point_id(self, c, j):
        """Gives the id of a point along a polyline, in the line's order.

        Available on polylines.

        Parameters
        ----------
        c : int
            The cell, as the loop over the view gives it.
        j : int
            The point's place along the line, below ``line_num_points(c)``.

        Returns
        -------
        int
            The point's id in the whole dataset.

        Examples
        --------
        The length of each polyline:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                length = 0.0
                for j in range(cells.line_num_points(c) - 1):
                    a = cells.point_position(cells.line_point_id(c, j))
                    b = cells.point_position(cells.line_point_id(c, j + 1))
                    length += (b - a).norm()
                out[cells.entity_id(c)] = length
        ```
        """

    # ── Geometry ────────────────────────────────────────────────────

    def corner_position(self, c, j):
        """Gives the position of one of the cell's points.

        Available on every cell.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the view gives it.
        j : int
            The point's number in the cell, as ``point_id`` takes it.

        Returns
        -------
        vec3
            The position, relative to the dataset's origin.

        Examples
        --------
        The mean of each cell's corners, along x:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                total = tack.vec3(0.0, 0.0, 0.0)
                for j in range(cells.NUM_POINTS):
                    total += cells.corner_position(c, j)
                out[cells.entity_id(c)] = total[0] / cells.NUM_POINTS
        ```
        """

    def point_position(self, p):
        """Gives the position of a point from its id.

        Available on polyhedra, polygons and polylines.

        Parameters
        ----------
        p : int
            The point's id in the whole dataset, such as ``point_id`` gives.

        Returns
        -------
        vec3
            The position, relative to the dataset's origin.

        Examples
        --------
        The mean of each cell's points, along x:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                total = tack.vec3(0.0, 0.0, 0.0)
                for j in range(cells.num_points(c)):
                    total += cells.point_position(cells.point_id(c, j))
                out[cells.entity_id(c)] = total[0] / cells.num_points(c)
        ```
        """

    def position(self, c, pc):
        """Gives the position at parametric coordinates in the cell.

        Available on cells with a shape.

        It follows the cell's own geometry, curved cells included.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the view gives it.
        pc : vec3
            The parametric coordinates.

        Returns
        -------
        vec3
            The position, relative to the dataset's origin.

        Examples
        --------
        The position of each cell's centre, along x:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                x = cells.position(c, cells.parametric_center())
                out[cells.entity_id(c)] = x[0]
        ```
        """

    def geometry_jacobian(self, c, pc):
        """Computes the derivative of position by parametric coordinates.

        Available on cells with a shape.

        Column ``k`` is the derivative along ``pc[k]``. A cell of fewer than three
        dimensions leaves its other columns zero, so its determinant is zero.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the view gives it.
        pc : vec3
            The parametric coordinates.

        Returns
        -------
        mat3
            The derivative.

        Examples
        --------
        How much each cell's map stretches volume at its centre:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                jacobian = cells.geometry_jacobian(c, cells.parametric_center())
                out[cells.entity_id(c)] = jacobian.determinant()
        ```
        """

    # ── The reference element ───────────────────────────────────────

    def parametric_center(self):
        """Gives the parametric coordinates of the reference element's centre.

        Available on cells with a shape.

        Returns
        -------
        vec3
            The parametric coordinates.

        Examples
        --------
        The height of each cell's centre:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                x = cells.position(c, cells.parametric_center())
                out[cells.entity_id(c)] = x[2]
        ```
        """

    def parametric_point(self, j):
        """Gives the parametric coordinates of a corner of the reference element.

        Available on cells with a shape.

        Parameters
        ----------
        j : int
            The corner's number, below ``NUM_POINTS``.

        Returns
        -------
        vec3
            The parametric coordinates.

        Examples
        --------
        The least determinant of the Jacobian over each cell's corners:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                least = 1e30
                for j in range(cells.NUM_POINTS):
                    jacobian = cells.geometry_jacobian(c, cells.parametric_point(j))
                    least = min(least, jacobian.determinant())
                out[cells.entity_id(c)] = least
        ```
        """

    def shape_function(self, j, pc):
        """Computes the weight of a corner at parametric coordinates.

        Available on cells with a shape.

        These are the linear functions of the shape, whatever the order of the geometry
        or of a field. For a field's value, use the field view's ``value``.

        Parameters
        ----------
        j : int
            The corner's number, below ``NUM_POINTS``.
        pc : vec3
            The parametric coordinates.

        Returns
        -------
        float
            The weight. The weights of all corners sum to one.

        Examples
        --------
        Corner positions weighted at each cell's centre, along y:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                pc = cells.parametric_center()
                y = 0.0
                for j in range(cells.NUM_POINTS):
                    y += cells.shape_function(j, pc) * cells.corner_position(c, j)[1]
                out[cells.entity_id(c)] = y
        ```
        """

    def interpolate(self, values, pc):
        """Interpolates corner values that the kernel has computed.

        Available on cells with a shape.

        Use it for a quantity you do not have as a field: compute it at each corner, keep
        it in a local array, and take its value at any point of the cell. It is linear,
        with the weights of ``shape_function``. For a field, use the field view's
        ``value``.

        Parameters
        ----------
        values : local array of a floating-point type
            One number for each corner, in the order of ``point_id``.
        pc : vec3
            The parametric coordinates.

        Returns
        -------
        float
            The value.

        Examples
        --------
        The square of x, computed at the corners and interpolated to each cell's centre:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                squares = tack.local_array(tack.f32, cells.NUM_POINTS)
                for j in range(cells.NUM_POINTS):
                    x = cells.corner_position(c, j)[0]
                    squares[j] = x * x
                pc = cells.parametric_center()
                out[cells.entity_id(c)] = cells.interpolate(squares, pc)
        ```
        """

    def is_inside(self, pc, tol):
        """Tells whether parametric coordinates are inside the cell's shape.

        Available on cells with a shape.

        A 2D shape does not look at the third coordinate, and a line looks only at the
        first.

        Parameters
        ----------
        pc : vec3
            The parametric coordinates.
        tol : float
            How far outside still counts as inside, in parametric units. Give 0.0 for the
            shape itself, with its boundary.

        Returns
        -------
        int
            1 or 0, for an ``if`` or a value.

        Examples
        --------
        Whether a point is in each cell's shape. It is in a hexahedron, not in a wedge:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                pc = tack.vec3(0.6, 0.6, 0.5)
                out[cells.entity_id(c)] = 1 if cells.is_inside(pc, 0.0) else 0
        ```
        """

    def shape_gradient(self, j, pc):
        """Computes the parametric gradient of a corner's weight.

        Available on cells with a shape.

        Parameters
        ----------
        j : int
            The corner's number, below ``NUM_POINTS``.
        pc : vec3
            The parametric coordinates.

        Returns
        -------
        vec3
            The derivative of ``shape_function(j, pc)`` along each parametric coordinate.

        Examples
        --------
        How fast x changes along the first parametric coordinate:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                pc = cells.parametric_center()
                rate = 0.0
                for j in range(cells.NUM_POINTS):
                    rate += cells.shape_gradient(j, pc)[0] * cells.corner_position(c, j)[0]
                out[cells.entity_id(c)] = rate
        ```
        """

    # ── Walking the faces ───────────────────────────────────────────

    def num_faces(self, c):
        """Counts the cell's faces.

        Available on every cell but vertices and lines.

        A 2D cell's faces are its edges, and a polyline's are its two end points.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the view gives it.

        Returns
        -------
        int
            The number of faces.

        Examples
        --------
        Each cell's number of faces:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                out[cells.entity_id(c)] = cells.num_faces(c)
        ```
        """

    def side_num_points(self, c, k):
        """Counts the points of one of the cell's faces.

        Available on every cell but vertices and lines.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the view gives it.
        k : int
            The face's number in the cell, below ``num_faces(c)``.

        Returns
        -------
        int
            The number of points.

        Examples
        --------
        The sum of the sizes of each cell's faces:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                total = 0
                for k in range(cells.num_faces(c)):
                    total += cells.side_num_points(c, k)
                out[cells.entity_id(c)] = total
        ```
        """

    def side_point_id(self, c, k, j):
        """Gives the id of a point of one of the cell's faces.

        Available on every cell but vertices and lines.

        On a 3D cell the points go round the face so that its normal points out of this
        cell. The cell on the face's other side has them in the opposite direction.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the view gives it.
        k : int
            The face's number in the cell, below ``num_faces(c)``.
        j : int
            The point's number in the face, below ``side_num_points(c, k)``.

        Returns
        -------
        int
            The point's id in the whole dataset.

        Examples
        --------
        The highest point id on each cell's first face:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                highest = 0
                for j in range(cells.side_num_points(c, 0)):
                    highest = max(highest, cells.side_point_id(c, 0, j))
                out[cells.entity_id(c)] = highest
        ```
        """

    def side_position(self, c, k, j):
        """Gives the position of a point of one of the cell's faces.

        Available on every cell but vertices and lines.

        The points come in the order ``side_point_id`` gives them.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the view gives it.
        k : int
            The face's number in the cell, below ``num_faces(c)``.
        j : int
            The point's number in the face, below ``side_num_points(c, k)``.

        Returns
        -------
        vec3
            The position, relative to the dataset's origin.

        Examples
        --------
        The volume of each 3D cell with planar faces, by the divergence theorem:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                volume = 0.0
                for k in range(cells.num_faces(c)):
                    a = cells.side_position(c, k, 0)
                    for j in range(1, cells.side_num_points(c, k) - 1):
                        b = cells.side_position(c, k, j)
                        d = cells.side_position(c, k, j + 1)
                        volume += a.dot(b.cross(d)) / 6.0
                out[cells.entity_id(c)] = volume
        ```
        """

    # ── The dataset's faces and edges ───────────────────────────────

    def face_id(self, c, k):
        """Gives the id of one of the cell's faces.

        Available on every cell but vertices and lines, with ``incidence="faces"``.

        Two cells that share a face give the same id. Use it to index an array with one
        value per face. Polyhedra and polygons have this method without asking for it.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the view gives it.
        k : int
            The face's number in the cell, below ``num_faces(c)``.

        Returns
        -------
        int
            The face's id in the whole dataset.

        Examples
        --------
        The sum of a face array over each cell's faces:

        ```python
        @tack.kernel
        def example(cells, values, out):
            for c in cells:
                total = 0.0
                for k in range(cells.num_faces(c)):
                    total += values[cells.face_id(c, k)]
                out[cells.entity_id(c)] = total
        ```
        """

    def face_side(self, c, k):
        """Tells which side of a face the cell is on.

        Available on every cell but vertices and lines, with ``incidence="faces"``.

        A face's normal points out of the cell on side 0 and into the cell on side 1.
        Polyhedra and polygons have this method without asking for it.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the view gives it.
        k : int
            The face's number in the cell, below ``num_faces(c)``.

        Returns
        -------
        int
            0 or 1.

        Examples
        --------
        The net flux out of each cell, from one flux per face along its normal:

        ```python
        @tack.kernel
        def example(cells, values, out):
            for c in cells:
                net = 0.0
                for k in range(cells.num_faces(c)):
                    flux = values[cells.face_id(c, k)]
                    net += flux if cells.face_side(c, k) == 0 else -flux
                out[cells.entity_id(c)] = net
        ```
        """

    def face_position(self, c, f, k):
        """Gives the place of a cell's face corner in the face's own order.

        Available on 2D and 3D cells with a shape, with ``incidence="faces"``.

        The cells on a face's two sides start and walk it differently. This translates
        corner ``k`` of the cell's face ``f`` to the number the ``"faces"`` domain gives
        that point, so both cells can read an array with a value per face corner.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the view gives it.
        f : int
            The face's number in the cell, below ``NUM_FACES``.
        k : int
            The corner's number in the cell's face, below ``face_num_points(f)``.

        Returns
        -------
        int
            The point's number in the face.

        Examples
        --------
        The sum of an array of shape ``(faces, 4)`` over each cell's face corners:

        ```python
        @tack.kernel
        def example(cells, corner_values, out):
            for c in cells:
                total = 0.0
                for f in range(cells.NUM_FACES):
                    for k in range(cells.face_num_points(f)):
                        at = cells.face_position(c, f, k)
                        total += corner_values[cells.face_id(c, f), at]
                out[cells.entity_id(c)] = total
        ```
        """

    def face_orientation(self, c, f):
        """Tells how the cell's walk round a face lines up with the face's own.

        Available on 2D and 3D cells with a shape, with ``incidence="faces"``.

        The result is ``2 * r + reflected``. The cell's first point of the face is the
        face's own point ``r``, and ``reflected`` is 1 if the cell goes round the other
        way. ``face_position`` does this translation for you.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the view gives it.
        f : int
            The face's number in the cell, below ``NUM_FACES``.

        Returns
        -------
        int
            The orientation.

        Notes
        -----
        A face of the cell that names a point twice has 8 added.

        Examples
        --------
        The number of faces each cell walks the other way:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                count = 0
                for f in range(cells.NUM_FACES):
                    count += cells.face_orientation(c, f) & 1
                out[cells.entity_id(c)] = count
        ```
        """

    def edge_id(self, c, e):
        """Gives the id of one of the cell's edges.

        Available on 2D and 3D cells with a shape, with ``incidence="edges"``.

        All cells that share an edge give the same id. Use it to index an array with one
        value per edge.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the view gives it.
        e : int
            The edge's number in the cell, below ``NUM_EDGES``.

        Returns
        -------
        int
            The edge's id in the whole dataset.

        Examples
        --------
        The sum of an edge array over each cell's edges:

        ```python
        @tack.kernel
        def example(cells, values, out):
            for c in cells:
                total = 0.0
                for e in range(cells.NUM_EDGES):
                    total += values[cells.edge_id(c, e)]
                out[cells.entity_id(c)] = total
        ```
        """

    def edge_sign(self, c, e):
        """Tells which way the cell runs along an edge.

        Available on 2D and 3D cells with a shape, with ``incidence="edges"``.

        An edge runs from its lower point id to its higher one.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the view gives it.
        e : int
            The edge's number in the cell, below ``NUM_EDGES``.

        Returns
        -------
        int
            1 if the cell's edge runs the same way, else -1.

        Examples
        --------
        The sum of an edge array, each value signed along the cell's own edge:

        ```python
        @tack.kernel
        def example(cells, values, out):
            for c in cells:
                total = 0.0
                for e in range(cells.NUM_EDGES):
                    total += cells.edge_sign(c, e) * values[cells.edge_id(c, e)]
                out[cells.entity_id(c)] = total
        ```
        """

    # ── The shape's tables ──────────────────────────────────────────

    def face_corner(self, f, k):
        """Gives the cell's number for a corner of one of its faces.

        Available on cells with a shape.

        A vertex and a line have no faces, so there is nothing to ask them for.

        Parameters
        ----------
        f : int
            The face's number in the cell, below ``NUM_FACES``.
        k : int
            The corner's number in the face, below ``face_num_points(f)``.

        Returns
        -------
        int
            The corner's number in the cell, as ``point_id`` takes it.

        Examples
        --------
        The highest corner number on each cell's first face:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                highest = 0
                for k in range(cells.face_num_points(0)):
                    highest = max(highest, cells.face_corner(0, k))
                out[cells.entity_id(c)] = highest
        ```
        """

    def face_num_points(self, f):
        """Counts the corners of one of the shape's faces.

        Available on cells with a shape.

        Parameters
        ----------
        f : int
            The face's number in the cell, below ``NUM_FACES``.

        Returns
        -------
        int
            2 on a 2D cell, whose faces are its edges, and 3 or 4 on a 3D one.

        Examples
        --------
        The number of triangular faces of each cell:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                count = 0
                for f in range(cells.NUM_FACES):
                    if cells.face_num_points(f) == 3:
                        count += 1
                out[cells.entity_id(c)] = count
        ```
        """

    def face_shape(self, f):
        """Gives the VTK cell type of one of the shape's faces.

        Available on cells with a shape.

        Parameters
        ----------
        f : int
            The face's number in the cell, below ``NUM_FACES``.

        Returns
        -------
        int
            3 for a line, 5 for a triangle or 9 for a quad.

        Examples
        --------
        The number of quad faces of each cell:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                count = 0
                for f in range(cells.NUM_FACES):
                    if cells.face_shape(f) == 9:
                        count += 1
                out[cells.entity_id(c)] = count
        ```
        """

    def edge_corner(self, e, k):
        """Gives the cell's number for an end of one of its edges.

        Available on cells with a shape.

        A vertex and a line have ``NUM_EDGES`` 0, so there is nothing to ask them for.

        Parameters
        ----------
        e : int
            The edge's number in the cell, below ``NUM_EDGES``.
        k : int
            0 for the edge's first end, 1 for its second.

        Returns
        -------
        int
            The corner's number in the cell, as ``point_id`` takes it.

        Examples
        --------
        The longest edge of each cell:

        ```python
        @tack.kernel
        def example(cells, out):
            for c in cells:
                longest = 0.0
                for e in range(cells.NUM_EDGES):
                    a = cells.corner_position(c, cells.edge_corner(e, 0))
                    b = cells.corner_position(c, cells.edge_corner(e, 1))
                    longest = max(longest, (b - a).norm())
                out[cells.entity_id(c)] = longest
        ```
        """


class Faces:
    """The view of a dataset's faces: a kernel's first parameter over ``"faces"``."""

    def entity_id(self, f):
        """Gives the face's id in the whole dataset.

        Available on every face.

        Use it to index an array with one value per face.

        Parameters
        ----------
        f : int
            The face, as the loop over the view gives it.

        Returns
        -------
        int
            The face's id.

        Examples
        --------
        Each face's number of points:

        ```python
        @tack.kernel
        def example(faces, out):
            for f in faces:
                out[faces.entity_id(f)] = faces.num_points(f)
        ```
        """

    def num_points(self, f):
        """Counts the face's points.

        Available on every face.

        Parameters
        ----------
        f : int
            The face, as the loop over the view gives it.

        Returns
        -------
        int
            The number of points.

        Examples
        --------
        The number of points of each triangle, and 0 for other faces:

        ```python
        @tack.kernel
        def example(faces, out):
            for f in faces:
                n = faces.num_points(f)
                out[faces.entity_id(f)] = n if n == 3 else 0
        ```
        """

    def point_id(self, f, j):
        """Gives the id of one of the face's points.

        Available on every face.

        The points of a 3D cell's face go round it so that the normal points out of the
        cell on side 0.

        Parameters
        ----------
        f : int
            The face, as the loop over the view gives it.
        j : int
            The point's number in the face, below ``num_points(f)``.

        Returns
        -------
        int
            The point's id in the whole dataset.

        Examples
        --------
        The highest point id of each face:

        ```python
        @tack.kernel
        def example(faces, out):
            for f in faces:
                highest = 0
                for j in range(faces.num_points(f)):
                    highest = max(highest, faces.point_id(f, j))
                out[faces.entity_id(f)] = highest
        ```
        """

    def corner_position(self, f, j):
        """Gives the position of one of the face's points.

        Available on every face.

        Parameters
        ----------
        f : int
            The face, as the loop over the view gives it.
        j : int
            The point's number in the face, below ``num_points(f)``.

        Returns
        -------
        vec3
            The position, relative to the dataset's origin.

        Examples
        --------
        The area of each planar face, from a fan of triangles:

        ```python
        @tack.kernel
        def example(faces, out):
            for f in faces:
                normal = tack.vec3(0.0, 0.0, 0.0)
                a = faces.corner_position(f, 0)
                for j in range(1, faces.num_points(f) - 1):
                    b = faces.corner_position(f, j) - a
                    d = faces.corner_position(f, j + 1) - a
                    normal += 0.5 * b.cross(d)
                out[faces.entity_id(f)] = normal.norm()
        ```
        """

    def point_position(self, p):
        """Gives the position of a point from its id.

        Available on faces of polyhedra.

        Parameters
        ----------
        p : int
            The point's id in the whole dataset, such as ``point_id`` gives.

        Returns
        -------
        vec3
            The position, relative to the dataset's origin.

        Examples
        --------
        The height of each face's first point:

        ```python
        @tack.kernel
        def example(faces, out):
            for f in faces:
                x = faces.point_position(faces.point_id(f, 0))
                out[faces.entity_id(f)] = x[2]
        ```
        """

    def num_sides(self, f):
        """Counts the cells on the face.

        Available on every face.

        Parameters
        ----------
        f : int
            The face, as the loop over the view gives it.

        Returns
        -------
        int
            2 between two cells, 1 on the boundary.

        Examples
        --------
        1 on each boundary face, 0 on the others:

        ```python
        @tack.kernel
        def example(faces, out):
            for f in faces:
                out[faces.entity_id(f)] = 1 if faces.num_sides(f) == 1 else 0
        ```
        """

    def side_cell(self, f, s):
        """Gives the id of the cell on one side of the face.

        Available on every face.

        The face's normal points from the cell on side 0 to the cell on side 1. A face on
        the boundary has a cell on side 0 only.

        Parameters
        ----------
        f : int
            The face, as the loop over the view gives it.
        s : int
            The side, 0 or 1.

        Returns
        -------
        int
            The cell's id in the whole dataset, or -1 if the side has no cell.

        Examples
        --------
        The jump of a cell array across each face, 0 on the boundary:

        ```python
        @tack.kernel
        def example(faces, values, out):
            for f in faces:
                jump = 0.0
                if faces.num_sides(f) == 2:
                    jump = values[faces.side_cell(f, 1)] - values[faces.side_cell(f, 0)]
                out[faces.entity_id(f)] = jump
        ```
        """

    def side_local(self, f, s):
        """Gives the face's number in the cell on one side of it.

        Available on every face.

        It is the ``k`` with which that cell's view names this face, as in
        ``cells.face_id(c, k)``.

        Parameters
        ----------
        f : int
            The face, as the loop over the view gives it.
        s : int
            The side, 0 or 1. Ask only for a side that has a cell.

        Returns
        -------
        int
            The face's number in the cell.

        Examples
        --------
        Each face's number in the cell on its side 0:

        ```python
        @tack.kernel
        def example(faces, out):
            for f in faces:
                out[faces.entity_id(f)] = faces.side_local(f, 0)
        ```
        """


class Edges:
    """The view of a dataset's edges: a kernel's first parameter over ``"edges"``."""

    def entity_id(self, e):
        """Gives the edge's id in the whole dataset.

        Available on every edge.

        Use it to index an array with one value per edge.

        Parameters
        ----------
        e : int
            The edge, as the loop over the view gives it.

        Returns
        -------
        int
            The edge's id.

        Examples
        --------
        The number 1 for each edge:

        ```python
        @tack.kernel
        def example(edges, out):
            for e in edges:
                out[edges.entity_id(e)] = 1
        ```
        """

    def point_id(self, e, j):
        """Gives the id of one end of the edge.

        Available on every edge.

        Parameters
        ----------
        e : int
            The edge, as the loop over the view gives it.
        j : int
            0 for the end with the lower point id, 1 for the other.

        Returns
        -------
        int
            The point's id in the whole dataset.

        Examples
        --------
        The difference of a point array along each edge:

        ```python
        @tack.kernel
        def example(edges, values, out):
            for e in edges:
                a = values[edges.point_id(e, 0)]
                b = values[edges.point_id(e, 1)]
                out[edges.entity_id(e)] = b - a
        ```
        """

    def corner_position(self, e, j):
        """Gives the position of one end of the edge.

        Available on every edge.

        Parameters
        ----------
        e : int
            The edge, as the loop over the view gives it.
        j : int
            The end, 0 or 1, as ``point_id`` takes it.

        Returns
        -------
        vec3
            The position, relative to the dataset's origin.

        Examples
        --------
        The length of each edge, taken as straight:

        ```python
        @tack.kernel
        def example(edges, out):
            for e in edges:
                along = edges.corner_position(e, 1) - edges.corner_position(e, 0)
                out[edges.entity_id(e)] = along.norm()
        ```
        """


class Field:
    """The view of a field: what a kernel gets for each ``Field`` it is given."""

    NODES: int
    """The number of nodes of a cell, each with one stored value (a degree of freedom)."""

    def value(self, c, pc):
        """Evaluates the field at parametric coordinates.

        Available on ``H1`` and ``L2`` fields on a shape, and ``Constant`` fields.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the domain's view gives it.
        pc : vec3
            The parametric coordinates in the cell.

        Returns
        -------
        float or vector
            The value, of the field's element type.

        Examples
        --------
        The field at each cell's centre:

        ```python
        @tack.kernel
        def example(cells, u, out):
            for c in cells:
                out[cells.entity_id(c)] = u.value(c, cells.parametric_center())
        ```
        """

    def corner_value(self, c, j):
        """Gives the field's value at one of the cell's points.

        Available on ``H1``, ``L2`` and ``Constant`` fields.

        This is the value at ``cells.point_id(c, j)`` as this cell sees it. An ``L2``
        field may have another value there in the next cell.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the domain's view gives it.
        j : int
            The point's number in the cell, as ``point_id`` takes it.

        Returns
        -------
        float or vector
            The value, of the field's element type.

        Examples
        --------
        The largest corner value of each cell:

        ```python
        @tack.kernel
        def example(cells, u, out):
            for c in cells:
                largest = u.corner_value(c, 0)
                for j in range(1, cells.NUM_POINTS):
                    largest = max(largest, u.corner_value(c, j))
                out[cells.entity_id(c)] = largest
        ```
        """

    def value_range(self, c):
        """Gives two numbers that the field stays between over the whole cell.

        Available on ``H1`` and ``L2`` fields on a shape, and ``Constant`` fields.

        A higher-order field can go beyond its corner values inside a cell. This bound
        holds there too, so use it to find the cells a contour may cross. It may be wider
        than the field's own range. The field must be a scalar.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the domain's view gives it.

        Returns
        -------
        low, high : float
            The lower and the upper bound.

        Examples
        --------
        1 for each cell where the field may be 2, and 0 for the others:

        ```python
        @tack.kernel
        def example(cells, u, out):
            for c in cells:
                low, high = u.value_range(c)
                out[cells.entity_id(c)] = 1 if low <= 2.0 <= high else 0
        ```
        """

    def parametric_gradient(self, c, pc):
        """Computes the derivative of a scalar field by parametric coordinates.

        Available on ``H1`` and ``L2`` fields on a shape, and ``Constant`` fields.

        For the gradient in the world, use ``td.world_gradient``.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the domain's view gives it.
        pc : vec3
            The parametric coordinates in the cell.

        Returns
        -------
        vec3
            The derivative along each parametric coordinate.

        Examples
        --------
        How fast the field changes along each cell's first parametric coordinate:

        ```python
        @tack.kernel
        def example(cells, u, out):
            for c in cells:
                gradient = u.parametric_gradient(c, cells.parametric_center())
                out[cells.entity_id(c)] = gradient[0]
        ```
        """

    def dof(self, c, k):
        """Gives the value stored at one of the cell's nodes.

        Available on ``H1`` and ``L2`` fields on a shape, and ``Constant`` fields.

        A cell has ``NODES`` of them. For a ``bernstein`` basis it is a coefficient, not
        the field's value at the node.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the domain's view gives it.
        k : int
            The node's number in the cell, below ``NODES``.

        Returns
        -------
        float or vector
            The stored value.

        Examples
        --------
        The mean of each cell's stored values, for any space and order:

        ```python
        @tack.kernel
        def example(cells, u, out):
            for c in cells:
                total = 0.0
                for k in range(u.NODES):
                    total += u.dof(c, k)
                out[cells.entity_id(c)] = total / u.NODES
        ```
        """

    def dof_index(self, c, k):
        """Gives the place of a node's value in the field's array.

        Available on ``H1`` and ``L2`` fields on a shape, and ``Constant`` fields.

        Neighbouring cells share the nodes of an ``H1`` field. When you write through this
        index from a loop over cells, use ``tack.atomic_add``.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the domain's view gives it.
        k : int
            The node's number in the cell, below ``NODES``.

        Returns
        -------
        int
            The index into ``field.values``.

        Examples
        --------
        The number of cells that share each node:

        ```python
        @tack.kernel
        def example(cells, u, out):
            for c in cells:
                for k in range(u.NODES):
                    tack.atomic_add(out, u.dof_index(c, k), 1.0)
        ```
        """

    def node_parametric(self, k):
        """Gives the parametric coordinates of one of the cell's nodes.

        Available on ``H1``, ``L2`` and ``Constant`` fields on a shape.

        Parameters
        ----------
        k : int
            The node's number in the cell, below ``NODES``.

        Returns
        -------
        vec3
            The parametric coordinates.

        Examples
        --------
        The sum of the heights of each cell's nodes:

        ```python
        @tack.kernel
        def example(cells, u, out):
            for c in cells:
                total = 0.0
                for k in range(u.NODES):
                    total += cells.position(c, u.node_parametric(k))[2]
                out[cells.entity_id(c)] = total
        ```
        """

    def at(self, i):
        """Gives the value of the entity the loop is at.

        Available on ``Values`` fields.

        Parameters
        ----------
        i : int or index vector
            The cell, face or edge, as the loop over the domain's view gives it.

        Returns
        -------
        float or vector
            The value.

        Examples
        --------
        Twice each cell's value:

        ```python
        @tack.kernel
        def example(cells, u, out):
            for c in cells:
                out[cells.entity_id(c)] = 2.0 * u.at(c)
        ```
        """

    def parametric_value(self, c, pc):
        """Evaluates a vector field in the reference element.

        Available on ``HDiv`` and ``HCurl`` fields.

        For the vector in the world, use ``td.hdiv_value`` or ``td.hcurl_value``.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the domain's view gives it.
        pc : vec3
            The parametric coordinates in the cell.

        Returns
        -------
        vec3
            The value along the parametric coordinates.

        Examples
        --------
        The first component at each cell's centre, in the reference element:

        ```python
        @tack.kernel
        def example(cells, u, out):
            for c in cells:
                out[cells.entity_id(c)] = u.parametric_value(c, cells.parametric_center())[0]
        ```
        """

    def parametric_divergence(self, c, pc):
        """Computes a vector field's divergence in the reference element.

        Available on ``HDiv`` fields.

        For the divergence in the world, use ``td.hdiv_div``.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the domain's view gives it.
        pc : vec3
            The parametric coordinates in the cell.

        Returns
        -------
        float
            The divergence by the parametric coordinates.

        Examples
        --------
        The net flux out of each cell, which this is for an order-1 field:

        ```python
        @tack.kernel
        def example(cells, u, out):
            for c in cells:
                pc = cells.parametric_center()
                out[cells.entity_id(c)] = u.parametric_divergence(c, pc)
        ```
        """

    def parametric_curl(self, c, pc):
        """Computes a vector field's curl in the reference element.

        Available on ``HCurl`` fields.

        For the curl in the world, use ``td.hcurl_curl``.

        Parameters
        ----------
        c : int or index vector
            The cell, as the loop over the domain's view gives it.
        pc : vec3
            The parametric coordinates in the cell.

        Returns
        -------
        vec3
            The curl by the parametric coordinates.

        Examples
        --------
        The curl's length at each cell's centre, in the reference element:

        ```python
        @tack.kernel
        def example(cells, u, out):
            for c in cells:
                curl = u.parametric_curl(c, cells.parametric_center())
                out[cells.entity_id(c)] = curl.norm()
        ```
        """


class SideTraces:
    """The view of a ``SideTraces`` field: a face's values as each of its cells has them."""

    def trace(self, f, s, j):
        """Gives the value at one of the face's points as one side has it.

        Available on ``SideTraces`` fields.

        Parameters
        ----------
        f : int
            The face, as the loop over the view gives it.
        s : int
            The side, 0 or 1. Ask only for a side that has a cell.
        j : int
            The point's number in the face, below ``num_points(f)``.

        Returns
        -------
        float or vector
            The value.

        Examples
        --------
        The jump at each face's first point, 0 on the boundary:

        ```python
        @tack.kernel
        def example(faces, u, out):
            for f in faces:
                jump = 0.0
                if faces.num_sides(f) == 2:
                    jump = u.trace(f, 1, 0) - u.trace(f, 0, 0)
                out[faces.entity_id(f)] = jump
        ```
        """

    def value(self, f, s, pc):
        """Evaluates one side's values at parametric coordinates of the face.

        Available on ``SideTraces`` fields.

        Parameters
        ----------
        f : int
            The face, as the loop over the view gives it.
        s : int
            The side, 0 or 1. Ask only for a side that has a cell.
        pc : vec3
            The parametric coordinates in the face.

        Returns
        -------
        float or vector
            The value.

        Examples
        --------
        The value at each face's centre, from the cell on side 0:

        ```python
        @tack.kernel
        def example(faces, u, out):
            for f in faces:
                out[faces.entity_id(f)] = u.value(f, 0, faces.parametric_center())
        ```
        """


class Nodes:
    """The view of a space's nodes: a kernel's first parameter over a space."""

    def node_count(self, i):
        """Counts the nodes that belong to the entity the loop is at.

        Available on every space with nodes.

        The loop goes over points, edges, faces or cells, whichever have nodes. Shared
        nodes belong to one entity, so the kernel sees each node once.

        Parameters
        ----------
        i : int or index vector
            The entity, as the loop over the view gives it.

        Returns
        -------
        int
            The number of nodes.

        Examples
        --------
        The number of nodes each value's entity has:

        ```python
        @tack.kernel
        def example(nodes, out):
            for i in nodes:
                for j in range(nodes.node_count(i)):
                    out[nodes.node_dof(i, j)] = nodes.node_count(i)
        ```
        """

    def node_dof(self, i, j):
        """Gives the place of a node's value in the field's array.

        Available on every space with nodes.

        No two nodes have the same place, so a kernel can write there without atomics.

        Parameters
        ----------
        i : int or index vector
            The entity, as the loop over the view gives it.
        j : int
            The node's number in the entity, below ``node_count(i)``.

        Returns
        -------
        int
            The index into the field's values.

        Examples
        --------
        One more in each value, which shows that each is visited once:

        ```python
        @tack.kernel
        def example(nodes, out):
            for i in nodes:
                for j in range(nodes.node_count(i)):
                    out[nodes.node_dof(i, j)] += 1.0
        ```
        """

    def node_position(self, i, j):
        """Gives the position of a node.

        Available on every space with nodes.

        It follows a curved geometry.

        Parameters
        ----------
        i : int or index vector
            The entity, as the loop over the view gives it.
        j : int
            The node's number in the entity, below ``node_count(i)``.

        Returns
        -------
        vec3
            The position, relative to the dataset's origin.

        Examples
        --------
        A field equal to the height:

        ```python
        @tack.kernel
        def example(nodes, out):
            for i in nodes:
                for j in range(nodes.node_count(i)):
                    out[nodes.node_dof(i, j)] = nodes.node_position(i, j)[2]
        ```
        """

    def node_parametric_point(self, i, j):
        """Gives the parametric coordinates of a node in its cell.

        Available on spaces whose nodes are each a cell's own.

        A node that cells share has no single place in a reference element, so an ``H1``
        space does not have this.

        Parameters
        ----------
        i : int or index vector
            The cell, as the loop over the view gives it.
        j : int
            The node's number in the cell, below ``node_count(i)``.

        Returns
        -------
        vec3
            The parametric coordinates.

        Examples
        --------
        A field that rises from 0 to 1 across every cell:

        ```python
        @tack.kernel
        def example(nodes, out):
            for i in nodes:
                for j in range(nodes.node_count(i)):
                    out[nodes.node_dof(i, j)] = nodes.node_parametric_point(i, j)[0]
        ```
        """

    def entity_id(self, i):
        """Gives the id of the point, edge, face or cell the loop is at.

        Available on every space with nodes.

        Parameters
        ----------
        i : int or index vector
            The entity, as the loop over the view gives it.

        Returns
        -------
        int
            The entity's id in the whole dataset.

        Examples
        --------
        The id of the entity each value belongs to:

        ```python
        @tack.kernel
        def example(nodes, out):
            for i in nodes:
                for j in range(nodes.node_count(i)):
                    out[nodes.node_dof(i, j)] = nodes.entity_id(i)
        ```
        """


# ── Core ────────────────────────────────────────────────────────────


class Python:
    """The Python built-ins a kernel can call, but for the mathematical ones."""

    def range(self, start, stop, step):
        """Loops over whole numbers, as in Python.

        As the kernel's outermost loop it is the parallel one. Inside that loop it runs in
        order. ``start`` and ``step`` may be left out.

        Parameters
        ----------
        start : int
            The first number, 0 if left out.
        stop : int
            The end, which the loop does not reach.
        step : int
            The distance between numbers, 1 if left out.

        Examples
        --------
        The sum of the whole numbers below each index:

        ```python
        @tack.kernel
        def example(out):
            for i in range(out.shape[0]):
                total = 0
                for j in range(i):
                    total += j
                out[i] = total
        ```
        """

    def len(self, array):
        """Gives the length of an array's first dimension.

        It is ``array.shape[0]``.

        Parameters
        ----------
        array : tack.Array
            One of the kernel's arrays.

        Returns
        -------
        int
            The length.

        Examples
        --------
        An array reversed:

        ```python
        @tack.kernel
        def example(x, out):
            for i in range(len(x)):
                out[i] = x[len(x) - 1 - i]
        ```
        """

    def print(self, *values):
        """Prints values from a kernel, for debugging.

        Iterations run at the same time, so their lines come in any order. Limit it to a
        few iterations with an ``if``. On Metal it does nothing.

        Parameters
        ----------
        *values : str or scalar
            Text written in place, and numbers.

        Examples
        --------
        One element, from one iteration:

        ```python
        @tack.kernel
        def example(x, out):
            for i in range(len(x)):
                out[i] = x[i]
                if i == 2:
                    print("x[2] is", x[i])
        ```
        """

    def any(self, mask):
        """Tells whether any component of a comparison is true.

        Parameters
        ----------
        mask : vector or matrix
            A comparison of vectors or matrices, such as ``v > 0.0``.

        Returns
        -------
        int
            1 or 0, for an ``if`` or a value.

        Examples
        --------
        1 where a vector has a negative component:

        ```python
        @tack.kernel
        def example(v, out):
            for i in range(len(v)):
                out[i] = 1.0 if any(v[i] < 0.0) else 0.0
        ```
        """

    def all(self, mask):
        """Tells whether every component of a comparison is true.

        Parameters
        ----------
        mask : vector or matrix
            A comparison of vectors or matrices, such as ``v > 0.0``.

        Returns
        -------
        int
            1 or 0, for an ``if`` or a value.

        Examples
        --------
        1 where a point is in the unit cube:

        ```python
        @tack.kernel
        def example(v, out):
            for i in range(len(v)):
                out[i] = 1.0 if all(0.0 <= v[i] <= 1.0) else 0.0
        ```
        """


class Texture:
    """A ``tack.texture3d`` as a kernel sees it."""

    def sample(self, u, v, w):
        """Interpolates the texture at a point.

        The coordinates go from 0, the first value along an axis, to 1, the last. A
        coordinate outside is moved to the nearer end.

        Parameters
        ----------
        u : float
            The coordinate along x, which varies fastest in the source array.
        v : float
            The coordinate along y.
        w : float
            The coordinate along z.

        Returns
        -------
        f32
            The value, linear between the stored ones along each axis.

        Examples
        --------
        Values along a line through the middle of the volume:

        ```python
        @tack.kernel
        def example(tex, out):
            for i in range(len(out)):
                u = float(i) / float(len(out) - 1)
                out[i] = tex.sample(u, 0.5, 0.5)
        ```
        """


class Math:
    """The mathematical functions a kernel calls by name, without importing them."""

    def abs(self, x):
        """Computes the absolute value.

        ``fabs`` is the same function.

        Parameters
        ----------
        x : scalar, vector or matrix
            The value.

        Returns
        -------
        scalar, vector or matrix
            The absolute value.
        """

    def min(self, a, b, *more):
        """Gives the smallest of two or more values.

        To take the smallest component of one vector, use ``v.min()``.

        Parameters
        ----------
        a : scalar, vector or matrix
            A value.
        b : scalar, vector or matrix
            Another. A scalar goes with every component of a vector.
        *more : scalar, vector or matrix
            Any number of further values.

        Returns
        -------
        scalar, vector or matrix
            The smallest value, component by component.
        """

    def max(self, a, b, *more):
        """Gives the largest of two or more values.

        To take the largest component of one vector, use ``v.max()``.

        Parameters
        ----------
        a : scalar, vector or matrix
            A value.
        b : scalar, vector or matrix
            Another. A scalar goes with every component of a vector.
        *more : scalar, vector or matrix
            Any number of further values.

        Returns
        -------
        scalar, vector or matrix
            The largest value, component by component.
        """

    def floor(self, x):
        """Rounds down to a whole number.

        The result is still a floating-point number. Use ``int(floor(x))`` for an index:
        ``int`` alone rounds toward zero, which differs below zero.

        Parameters
        ----------
        x : float, vector or matrix
            The value.

        Returns
        -------
        float, vector or matrix
            The whole number.
        """

    def ceil(self, x):
        """Rounds up to a whole number.

        The result is still a floating-point number.

        Parameters
        ----------
        x : float, vector or matrix
            The value.

        Returns
        -------
        float, vector or matrix
            The whole number.
        """

    def sqrt(self, x):
        """Computes the square root.

        Parameters
        ----------
        x : float, vector or matrix
            The value. The root of a negative number is NaN.

        Returns
        -------
        float, vector or matrix
            The square root.
        """

    def pow(self, base, exponent):
        """Raises a value to a power, as ``base ** exponent``.

        Parameters
        ----------
        base : scalar, vector or matrix
            The base.
        exponent : scalar, vector or matrix
            The exponent.

        Returns
        -------
        scalar, vector or matrix
            The power.
        """

    def exp(self, x):
        """Computes ``e`` to a power.

        Parameters
        ----------
        x : float, vector or matrix
            The exponent.

        Returns
        -------
        float, vector or matrix
            The power.
        """

    def exp2(self, x):
        """Computes 2 to a power.

        Parameters
        ----------
        x : float, vector or matrix
            The exponent.

        Returns
        -------
        float, vector or matrix
            The power.
        """

    def log(self, x):
        """Computes the natural logarithm.

        Parameters
        ----------
        x : float, vector or matrix
            The value. The logarithm of 0 is minus infinity, and below 0 it is NaN.

        Returns
        -------
        float, vector or matrix
            The logarithm.
        """

    def log2(self, x):
        """Computes the logarithm in base 2.

        Parameters
        ----------
        x : float, vector or matrix
            The value, as ``log`` takes it.

        Returns
        -------
        float, vector or matrix
            The logarithm.
        """

    def log10(self, x):
        """Computes the logarithm in base 10.

        Parameters
        ----------
        x : float, vector or matrix
            The value, as ``log`` takes it.

        Returns
        -------
        float, vector or matrix
            The logarithm.
        """

    def sin(self, x):
        """Computes the sine.

        Parameters
        ----------
        x : float, vector or matrix
            The angle in radians.

        Returns
        -------
        float, vector or matrix
            The sine.
        """

    def cos(self, x):
        """Computes the cosine.

        Parameters
        ----------
        x : float, vector or matrix
            The angle in radians.

        Returns
        -------
        float, vector or matrix
            The cosine.
        """

    def tan(self, x):
        """Computes the tangent.

        Parameters
        ----------
        x : float, vector or matrix
            The angle in radians.

        Returns
        -------
        float, vector or matrix
            The tangent.
        """

    def asin(self, x):
        """Computes the angle with a given sine.

        Parameters
        ----------
        x : float, vector or matrix
            The sine, from -1 to 1.

        Returns
        -------
        float, vector or matrix
            The angle in radians, from -π/2 to π/2.
        """

    def acos(self, x):
        """Computes the angle with a given cosine.

        Parameters
        ----------
        x : float, vector or matrix
            The cosine, from -1 to 1.

        Returns
        -------
        float, vector or matrix
            The angle in radians, from 0 to π.
        """

    def atan(self, x):
        """Computes the angle with a given tangent.

        Parameters
        ----------
        x : float, vector or matrix
            The tangent.

        Returns
        -------
        float, vector or matrix
            The angle in radians, from -π/2 to π/2.
        """

    def atan2(self, y, x):
        """Computes the angle of the point ``(x, y)`` seen from the origin.

        Parameters
        ----------
        y : float, vector or matrix
            The point's y, which comes first.
        x : float, vector or matrix
            The point's x.

        Returns
        -------
        float, vector or matrix
            The angle in radians, from -π to π.
        """

    def sinh(self, x):
        """Computes the hyperbolic sine.

        Parameters
        ----------
        x : float, vector or matrix
            The value.

        Returns
        -------
        float, vector or matrix
            The hyperbolic sine.
        """

    def cosh(self, x):
        """Computes the hyperbolic cosine.

        Parameters
        ----------
        x : float, vector or matrix
            The value.

        Returns
        -------
        float, vector or matrix
            The hyperbolic cosine.
        """

    def tanh(self, x):
        """Computes the hyperbolic tangent.

        Parameters
        ----------
        x : float, vector or matrix
            The value.

        Returns
        -------
        float, vector or matrix
            The hyperbolic tangent.
        """


class Build:
    """The names that build a vector or a matrix inside a kernel."""

    def vec2(self, x, y):
        """Builds a 2-vector.

        One scalar gives every component. A list, ``[x, y]``, is a vector too.

        Parameters
        ----------
        x : scalar
            The first component.
        y : scalar
            The second.

        Returns
        -------
        vec2
            The vector.

        Examples
        --------
        The length of the vector from the origin to ``(x, 1)``:

        ```python
        @tack.kernel
        def example(x, out):
            for i in range(len(x)):
                out[i] = tack.vec2(x[i], 1.0).norm()
        ```
        """

    def vec3(self, x, y, z):
        """Builds a 3-vector.

        One scalar gives every component. A list, ``[x, y, z]``, is a vector too.

        Parameters
        ----------
        x : scalar
            The first component.
        y : scalar
            The second.
        z : scalar
            The third.

        Returns
        -------
        vec3
            The vector.

        Examples
        --------
        A sum that starts from the zero vector:

        ```python
        @tack.kernel
        def example(x, out):
            for i in range(len(x)):
                total = tack.vec3(0.0)
                total += [x[i], 1.0, 2.0]
                out[i] = total.sum()
        ```
        """

    def vec4(self, x, y, z, w):
        """Builds a 4-vector.

        One scalar gives every component. A list of four is a vector too.

        Parameters
        ----------
        x : scalar
            The first component.
        y : scalar
            The second.
        z : scalar
            The third.
        w : scalar
            The fourth.

        Returns
        -------
        vec4
            The vector.

        Examples
        --------
        The largest of four numbers:

        ```python
        @tack.kernel
        def example(x, out):
            for i in range(len(x)):
                out[i] = tack.vec4(x[i], 0.0, 1.0, -x[i]).max()
        ```
        """

    def mat2(self, row0, row1):
        """Builds a 2×2 matrix from its rows.

        Four numbers, row by row, work too.

        Parameters
        ----------
        row0 : vector
            The first row.
        row1 : vector
            The second.

        Returns
        -------
        mat2
            The matrix.

        Examples
        --------
        The vector ``(1, 0)`` turned by an angle, and its height:

        ```python
        @tack.kernel
        def example(x, out):
            for i in range(len(x)):
                turn = tack.mat2([cos(x[i]), -sin(x[i])], [sin(x[i]), cos(x[i])])
                out[i] = (turn @ tack.vec2(1.0, 0.0)).y
        ```
        """

    def mat3(self, row0, row1, row2):
        """Builds a 3×3 matrix from its rows.

        Nine numbers, row by row, work too.

        Parameters
        ----------
        row0 : vector
            The first row.
        row1 : vector
            The second.
        row2 : vector
            The third.

        Returns
        -------
        mat3
            The matrix.

        Examples
        --------
        The determinant of a diagonal matrix:

        ```python
        @tack.kernel
        def example(x, out):
            for i in range(len(x)):
                m = tack.mat3([x[i], 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0])
                out[i] = m.determinant()
        ```
        """

    def mat4(self, row0, row1, row2, row3):
        """Builds a 4×4 matrix from its rows.

        Sixteen numbers, row by row, work too.

        Parameters
        ----------
        row0 : vector
            The first row.
        row1 : vector
            The second.
        row2 : vector
            The third.
        row3 : vector
            The fourth.

        Returns
        -------
        mat4
            The matrix.

        Examples
        --------
        A point moved by 2 along x:

        ```python
        @tack.kernel
        def example(x, out):
            for i in range(len(x)):
                move = tack.mat4([1.0, 0.0, 0.0, 2.0], [0.0, 1.0, 0.0, 0.0],
                                 [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0])
                out[i] = (move @ tack.vec4(x[i], 0.0, 0.0, 1.0)).x
        ```
        """

    def mat(self, *rows):
        """Builds a matrix of any shape up to 4×4 from its rows.

        Parameters
        ----------
        *rows : vector
            The rows, all of one length.

        Returns
        -------
        matrix
            The matrix.

        Examples
        --------
        A 3-vector taken to a 2-vector, and its sum:

        ```python
        @tack.kernel
        def example(x, out):
            for i in range(len(x)):
                m = tack.mat([1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
                out[i] = (m @ tack.vec3(x[i], 5.0, 1.0)).sum()
        ```
        """


class Vector:
    """The methods of a vector in a kernel."""

    def dot(self, other):
        """Computes the dot product.

        ``v @ other`` is the same.

        Parameters
        ----------
        other : vector
            A vector of the same size.

        Returns
        -------
        scalar
            The product.

        Examples
        --------
        Each vector's part along a direction:

        ```python
        @tack.kernel
        def example(v, out):
            for i in range(len(v)):
                out[i] = v[i].dot([0.0, 0.0, 1.0])
        ```
        """

    def cross(self, other):
        """Computes the cross product of two 3-vectors.

        Parameters
        ----------
        other : vec3
            The other vector.

        Returns
        -------
        vec3
            The product, at right angles to both.

        Examples
        --------
        The area each vector spans with the x axis:

        ```python
        @tack.kernel
        def example(v, out):
            for i in range(len(v)):
                out[i] = v[i].cross([1.0, 0.0, 0.0]).norm()
        ```
        """

    def norm(self, eps):
        """Computes the length.

        A matrix has this method too, over all its entries.

        Parameters
        ----------
        eps : float
            A number added under the square root, which keeps the length of a zero vector
            above zero. Leave it out to add nothing.

        Returns
        -------
        float
            The length, ``sqrt(v.norm_sqr() + eps)``.

        Examples
        --------
        The length of each vector:

        ```python
        @tack.kernel
        def example(v, out):
            for i in range(len(v)):
                out[i] = v[i].norm()
        ```
        """

    def norm_sqr(self):
        """Computes the length squared.

        It needs no square root, so use it to compare lengths. A matrix has it too.

        Returns
        -------
        scalar
            The sum of the squares.

        Examples
        --------
        1 where a vector is longer than 2:

        ```python
        @tack.kernel
        def example(v, out):
            for i in range(len(v)):
                out[i] = 1.0 if v[i].norm_sqr() > 4.0 else 0.0
        ```
        """

    def normalized(self, eps):
        """Gives the vector of length 1 in the same direction.

        A zero vector has no direction, and gives NaN if you leave ``eps`` out.

        Parameters
        ----------
        eps : float
            A number added to the length before dividing by it. With it, a zero vector
            gives zero and any other a length just under 1.

        Returns
        -------
        vector
            ``v / (v.norm() + eps)``.

        Examples
        --------
        The z component of each unit vector:

        ```python
        @tack.kernel
        def example(v, out):
            for i in range(len(v)):
                out[i] = v[i].normalized().z
        ```
        """

    def sum(self):
        """Adds the components.

        A matrix has this method too, over all its entries.

        Returns
        -------
        scalar
            The sum.

        Examples
        --------
        The sum of each vector's components:

        ```python
        @tack.kernel
        def example(v, out):
            for i in range(len(v)):
                out[i] = v[i].sum()
        ```
        """

    def min(self):
        """Gives the smallest component.

        Returns
        -------
        scalar
            The component.

        Examples
        --------
        The smallest component of each vector:

        ```python
        @tack.kernel
        def example(v, out):
            for i in range(len(v)):
                out[i] = v[i].min()
        ```
        """

    def max(self):
        """Gives the largest component.

        Returns
        -------
        scalar
            The component.

        Examples
        --------
        The largest absolute component of each vector:

        ```python
        @tack.kernel
        def example(v, out):
            for i in range(len(v)):
                out[i] = abs(v[i]).max()
        ```
        """

    def outer_product(self, other):
        """Computes the matrix of every product of two components.

        Parameters
        ----------
        other : vector
            Another vector, of any size up to 4.

        Returns
        -------
        matrix
            The matrix whose entry ``[i, j]`` is ``v[i] * other[j]``.

        Examples
        --------
        The trace of each vector's product with itself, its length squared:

        ```python
        @tack.kernel
        def example(v, out):
            for i in range(len(v)):
                out[i] = v[i].outer_product(v[i]).trace()
        ```
        """


class Matrix:
    """The methods of a matrix in a kernel."""

    def transpose(self):
        """Swaps rows and columns.

        Returns
        -------
        matrix
            The transposed matrix.

        Examples
        --------
        The entry in the first row and second column after the swap:

        ```python
        @tack.kernel
        def example(m, out):
            for i in range(len(m)):
                out[i] = m[i].transpose()[0, 1]
        ```
        """

    def trace(self):
        """Adds the entries on the diagonal of a square matrix.

        Returns
        -------
        scalar
            The sum.

        Examples
        --------
        The trace of each matrix:

        ```python
        @tack.kernel
        def example(m, out):
            for i in range(len(m)):
                out[i] = m[i].trace()
        ```
        """

    def determinant(self):
        """Computes the determinant of a 2×2 or 3×3 matrix.

        Returns
        -------
        scalar
            The determinant.

        Examples
        --------
        The determinant of each matrix:

        ```python
        @tack.kernel
        def example(m, out):
            for i in range(len(m)):
                out[i] = m[i].determinant()
        ```
        """

    def inverse(self):
        """Computes the inverse of a 2×2 or 3×3 matrix.

        It divides by the determinant without testing it. A matrix with determinant 0 gives
        infinities or NaN.

        Returns
        -------
        matrix
            The inverse.

        Examples
        --------
        The first component of the solution of ``m @ x = (1, 1)``:

        ```python
        @tack.kernel
        def example(m, out):
            for i in range(len(m)):
                out[i] = (m[i].inverse() @ tack.vec2(1.0, 1.0)).x
        ```
        """


#: How a page writes a description's methods: ``cells.point_id``, ``v.dot``.
PREFIXES = {
    "Cells": "cells.", "Faces": "faces.", "Edges": "edges.", "Field": "u.", "SideTraces": "u.",
    "Nodes": "nodes.", "Python": "", "Texture": "tex.", "Math": "", "Build": "tack.",
    "Vector": "v.", "Matrix": "m.",
}

#: A page's entries by topic, in order (``docs/_ext/kernel_api.py`` says what each may be).
PAGES = {
    "language": {
        "Loops": ("Python.range", "tack.ndindex"),
        "Arrays and textures": ("Python.len", "tack.local_array", "tack.local_array_like",
                                "Texture.sample"),
        "Debugging": ("Python.print",),
    },
    "math": {
        "Size and rounding": ("Math.abs", "Math.min", "Math.max", "Math.floor", "Math.ceil"),
        "Powers and logarithms": ("Math.sqrt", "Math.pow", "Math.exp", "Math.exp2", "Math.log",
                                  "Math.log2", "Math.log10"),
        "Trigonometry": ("Math.sin", "Math.cos", "Math.tan", "Math.asin", "Math.acos",
                         "Math.atan", "Math.atan2", "Math.sinh", "Math.cosh", "Math.tanh"),
        "Helpers in tack.math": ("tack.math.clamp", "tack.math.saturate", "tack.math.mix",
                                 "tack.math.step", "tack.math.smoothstep", "tack.math.fract",
                                 "tack.math.sign", "tack.math.length", "tack.math.distance",
                                 "tack.math.normalize"),
    },
    "vectors": {
        "Build a vector or matrix": ("Build.vec2", "Build.vec3", "Build.vec4", "Build.mat2",
                                     "Build.mat3", "Build.mat4", "Build.mat", "tack.identity"),
        "Vector methods": ("Vector.dot", "Vector.cross", "Vector.norm", "Vector.norm_sqr",
                           "Vector.normalized", "Vector.sum", "Vector.min", "Vector.max",
                           "Vector.outer_product"),
        "Matrix methods": ("Matrix.transpose", "Matrix.trace", "Matrix.determinant",
                           "Matrix.inverse"),
        "Compare and choose": ("Python.any", "Python.all", "tack.select"),
    },
    "parallel": {
        "Atomic updates": ("tack.atomic_add", "tack.atomic_min", "tack.atomic_max"),
        "Reduce over a workgroup": ("tack.block_sum", "tack.block_min", "tack.block_max"),
        "Share memory in a workgroup": ("tack.shared", "tack.shared_like", "tack.barrier",
                                        "tack.thread_id"),
    },
    "random": {
        "Draw in a kernel": ("tack.random.seed", "tack.random.uniform", "tack.random.normal",
                             "tack.random.direction2", "tack.random.direction3",
                             "tack.random.advance"),
        "Draw the same numbers in NumPy": (
            "tack.random.np_seed", "tack.random.np_uniform", "tack.random.np_normal",
            "tack.random.np_direction2", "tack.random.np_direction3", "tack.random.np_advance"),
    },
    "cells": {
        "Ids and points": ("Cells.entity_id", "Cells.point_id", "Cells.num_points",
                           "Cells.line_num_points", "Cells.line_point_id"),
        "Geometry": ("Cells.corner_position", "Cells.point_position", "Cells.position",
                     "Cells.geometry_jacobian"),
        "The reference element": ("Cells.parametric_center", "Cells.parametric_point",
                                  "Cells.shape_function", "Cells.shape_gradient",
                                  "Cells.interpolate", "Cells.is_inside"),
        "Walk the cell's faces": ("Cells.num_faces", "Cells.side_num_points",
                                  "Cells.side_point_id", "Cells.side_position"),
        "Find the dataset's faces and edges": (
            "Cells.face_id", "Cells.face_side", "Cells.face_position", "Cells.face_orientation",
            "Cells.edge_id", "Cells.edge_sign"),
        "The shape's tables": ("Cells.face_corner", "Cells.face_num_points", "Cells.face_shape",
                               "Cells.edge_corner"),
    },
    "faces": {
        "Ids and points": ("Faces.entity_id", "Faces.num_points", "Faces.point_id"),
        "Geometry": ("Faces.corner_position", "Faces.point_position"),
        "The cells on each side": ("Faces.num_sides", "Faces.side_cell", "Faces.side_local"),
    },
    "edges": {
        "Ids and points": ("Edges.entity_id", "Edges.point_id"),
        "Geometry": ("Edges.corner_position",),
    },
    "fields": {
        "Values": ("Field.value", "Field.corner_value", "Field.value_range",
                   "Field.at"),
        "Degrees of freedom": ("Field.dof", "Field.dof_index", "Field.node_parametric"),
        "Derivatives": ("Field.parametric_gradient",
                        "see tack.dataset.world_gradient",
                        "see tack.dataset.world_hessian",
                        "see tack.dataset.world_jet"),
        "Vector fields on faces and edges": (
            "see tack.dataset.hdiv_value", "see tack.dataset.hdiv_div",
            "see tack.dataset.hcurl_value", "see tack.dataset.hcurl_curl",
            "Field.parametric_value", "Field.parametric_divergence", "Field.parametric_curl"),
        "Values on each side of a face": ("SideTraces.trace", "SideTraces.value"),
    },
    "nodes": {
        "Nodes": ("Nodes.node_count", "Nodes.node_dof", "Nodes.node_position",
                  "Nodes.node_parametric_point", "Nodes.entity_id"),
    },
}
