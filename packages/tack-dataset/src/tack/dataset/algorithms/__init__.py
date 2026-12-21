# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Every algorithm on ``tack.dataset`` datasets, one module each; ``tack.dataset``
re-exports them all."""

import sys as _sys
from importlib import import_module as _import_module
from types import ModuleType as _ModuleType

__all__ = [
    "CellGeometry",
    "Cuts",
    "EdgeKind",
    "FaceGeometry",
    "FlowQuantities",
    "Integrals",
    "ParticleStatus",
    "Statistics",
    "advect",
    "as_polygons",
    "as_polyhedra",
    "average_down",
    "boundary_faces",
    "cell_centers",
    "cell_geometry",
    "cell_ids",
    "cell_quality",
    "check_winding",
    "clip",
    "composite",
    "connected_components",
    "contour",
    "convert",
    "cross",
    "cylindrical",
    "deposit",
    "divergence",
    "dot",
    "dual_grid",
    "edge_lengths",
    "entropy",
    "extract_cells",
    "extract_edges",
    "extract_extent",
    "extract_geometry",
    "extract_points",
    "extract_surface",
    "face_centers",
    "face_geometry",
    "feature_edges",
    "finite_differences",
    "flow_quantities",
    "generate_global_ids",
    "ghost_cells",
    "ghost_points",
    "glyphs",
    "gradients",
    "halo_catalog",
    "implicit_values",
    "integrate",
    "interpolate",
    "isovolume",
    "jump",
    "kd_cuts",
    "log_values",
    "magnitude",
    "mask",
    "mask_points",
    "merge_pieces",
    "merge_points",
    "net_flux",
    "outliers",
    "perot",
    "point_elevation",
    "point_ids",
    "point_normals",
    "probe",
    "project",
    "redistribute",
    "remove_ghosts",
    "shrink",
    "slice",
    "slice_plane",
    "sph_density",
    "sph_interpolate",
    "spherical",
    "split",
    "statistics",
    "streamlines",
    "subdivide",
    "surface_normals",
    "tetrahedralize",
    "threshold",
    "threshold_points",
    "transform",
    "triangulate",
    "tubes",
    "update_ghosts",
    "upwind_flux",
    "values_at_centers",
    "voxel_downsample",
    "voxelize",
    "warp",
]


_MODULES = {
    "CellGeometry": "cell_geometry",
    "Cuts": "redistribute",
    "EdgeKind": "feature_edges",
    "FaceGeometry": "face_geometry",
    "FlowQuantities": "flow_quantities",
    "Integrals": "integrate",
    "ParticleStatus": "advect",
    "Statistics": "statistics",
    "average_down": "amr_ghosts",
    "kd_cuts": "redistribute",
    "slice_plane": "slice",
    "sph_density": "sph",
    "sph_interpolate": "sph",
    "update_ghosts": "ghost_cells",
}


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = _import_module(f".{_MODULES.get(name, name)}", __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()).union(__all__))


class _AlgorithmPackage(_ModuleType):
    def __setattr__(self, name, value):
        # Importlib publishes each loaded child module on its parent. Keep the
        # public function even when a caller imports the implementation first.
        if (isinstance(value, _ModuleType) and name in __all__
                and value.__name__ == f"{__name__}.{name}"):
            value = getattr(value, name)
        super().__setattr__(name, value)


_sys.modules[__name__].__class__ = _AlgorithmPackage
