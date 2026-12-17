# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The frame protocol (plan ``octrees.md``, D12): rendering over MPI ranks when only
rank 0 shows the picture.

A renderer over ranks (``OctreeRenderer``, ``AMRRenderer`` of a part a rank) renders
when every rank calls ``render`` together. An application whose window, camera and
transfer function live on rank 0 alone uses ``Frames``: rank 0 calls ``render`` as
it would the renderer's, which sends the frame (the view, the picture's size, the
table, its range, the depth, the options) to every rank; the others ``serve``,
rendering each frame they are sent until rank 0 ``stop``\\ s. Rank 0 gets the
composited picture.

A frame also names the renderer it is for (``token``): when it differs from the
last, every rank makes its renderer again (``make(token)``, collective), so rank 0
can change the field, the reconstruction or the data between frames.
"""

__all__ = ["Frames"]


class Frames:
    """Renders frames over MPI ranks that rank 0 asks for.

    Parameters
    ----------
    world : tack.communication.World
        The ranks.
    make : callable
        ``make(token)`` gives this rank's renderer for a frame's ``token``;
        called on every rank together when the token changes (a renderer over
        ranks is made collectively).

    Notes
    -----
    In one process ``render`` renders, and ``serve`` and ``stop`` do nothing.
    """

    def __init__(self, world, make):
        self.world = world
        self._make = make
        self._token = object()          # no frame's: the first makes the renderer
        #: The renderer of the last frame.
        self.renderer = None

    def _sent(self, message=None):
        """Rank 0's ``message``, on every rank (collective)."""
        return self.world._allgather(message if self.world.rank == 0 else None)[0]

    def render(self, view, size, table, lo=None, hi=None, depth=None, token=None, **options):
        """Renders a frame on every rank; on rank 0, which calls it.

        Parameters
        ----------
        view, size, table, lo, hi, depth, **options
            As the renderer's ``render``; ``world_unit_distance`` gives the
            opacity's unit in world distance instead of ``unit_distance``'s finest
            cells (the renderer's ``cell`` is known once it is made).
        token : object, optional
            What the frame is rendered with, compared by equality: when it
            differs from the last frame's, every rank makes its renderer again.

        Returns
        -------
        numpy.ndarray or None
            The composited ``(h, w, 4)`` picture.
        """
        if self.world.rank != 0:
            raise RuntimeError("Frames.render is rank 0's; the other ranks serve()")
        frame = {"view": view, "size": tuple(int(v) for v in size), "table": table,
                 "lo": lo, "hi": hi, "depth": depth, "options": options}
        if self.world.size > 1:
            self._sent(("frame", frame, token))
        return self._rendered(frame, token)

    def serve(self):
        """On every rank but 0: renders the frames rank 0 sends until it stops."""
        if self.world.rank == 0:
            raise RuntimeError("Frames.serve is for the ranks other than 0")
        while True:
            message = self._sent()
            if message[0] == "stop":
                return
            _, frame, token = message
            self._rendered(frame, token)

    def stop(self):
        """On rank 0: ends the other ranks' ``serve``."""
        if self.world.rank == 0 and self.world.size > 1:
            self._sent(("stop",))

    def _rendered(self, frame, token):
        if token != self._token or self.renderer is None:
            self.renderer = self._make(token)
            self._token = token
        options = dict(frame["options"])
        if "world_unit_distance" in options:
            # Opacity per world distance, as VTK gives it, in the renderer's finest cells.
            options["unit_distance"] = options.pop("world_unit_distance") / self.renderer.cell
        return self.renderer.render(frame["view"], frame["size"], frame["table"], frame["lo"],
                                    frame["hi"], frame["depth"], **options)
