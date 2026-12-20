# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Tack's dataset API: see ``docs/vis-guide/reference/dataset-api.md``.

``shapes`` holds the linear cells as template classes; ``arrays`` the
arrays a field's values may be, explicit or implicit; ``topology`` the
unstructured and structured topologies and the faces and edges derived from
them; ``polyhedra`` the polyhedral and polygonal ones; ``spaces`` where a
field's values live on a topology; ``dataset`` fields, ``DataSet`` and
``for_each``; ``partitioned`` a dataset in pieces; ``carry`` how algorithms
carry fields; ``implicit`` the implicit functions; ``locator`` the cell
locator; ``sources`` the wavelet and tangle; ``algorithms`` every algorithm,
one module each, all re-exported here.
"""

from importlib import import_module as _import_module

from tack.dataset import (
    algorithms,
    implicit,
    kinds,
    polyhedra,
    shapes,
    sources,
    spaces,
    units,
)
from tack.dataset._stop import Stopped, check_stop, stop_when, stopping
from tack.dataset.amr import AMRDataSet
from tack.dataset.box_set import BoxSetTopology
from tack.dataset.carry import Interpolate, Pieces, Same, Take, carry
from tack.dataset.dataset import (
    DataSet,
    Field,
    for_each,
    point_cloud,
    rectilinear_grid,
    uniform_grid,
)
from tack.dataset.ghosts import Ghosts, drop_marks, keep_marks, owned_values, visible
from tack.dataset.global_ids import GlobalIds
from tack.dataset.implicit import (
    Box,
    Cylinder,
    Difference,
    Intersection,
    Plane,
    Planes,
    SelectionLoop,
    Sphere,
    Transformed,
    Union,
)
from tack.dataset.kinds import Kind
from tack.dataset.locator import CellLocator, Locations
from tack.dataset.nodal import from_nodal, to_nodal
from tack.dataset.octree import OctreeDataSet
from tack.dataset.partitioned import PartitionedDataSet
from tack.dataset.point_locator import PointLocator
from tack.dataset.polyhedra import (
    PolygonalTopology,
    PolyhedralTopology,
    PolylineTopology,
    SizeBuckets,
    orient,
)
from tack.dataset.sets import Set
from tack.dataset.sources import amr_gaussian_pulse, tangle, wavelet
from tack.dataset.spaces import H1, L2, Constant, SideTraces, Space, Values
from tack.dataset.temporal import (
    Advection,
    Pathlines,
    RunningStatistics,
    Streaklines,
    TimeDerivative,
    Trajectories,
    extend_paths,
)
from tack.dataset.topology import StructuredTopology, UnstructuredTopology
from tack.dataset.vector_spaces import HCurl, HDiv, hcurl_curl, hcurl_value, hdiv_div, hdiv_value

__all__ = [
    "H1",
    "L2",
    "AMRDataSet",
    "Advection",
    "Box",
    "BoxSetTopology",
    "CellGeometry",
    "CellLocator",
    "Constant",
    "Cylinder",
    "DataSet",
    "Difference",
    "EdgeKind",
    "FaceGeometry",
    "Field",
    "FlowQuantities",
    "Ghosts",
    "GlobalIds",
    "HCurl",
    "HDiv",
    "Integrals",
    "Interpolate",
    "Intersection",
    "Kind",
    "Locations",
    "OctreeDataSet",
    "ParticleStatus",
    "PartitionedDataSet",
    "Pathlines",
    "Pieces",
    "Plane",
    "Planes",
    "PointLocator",
    "PolygonalTopology",
    "PolyhedralTopology",
    "PolylineTopology",
    "RunningStatistics",
    "Same",
    "SelectionLoop",
    "Set",
    "SideTraces",
    "SizeBuckets",
    "Space",
    "Sphere",
    "Statistics",
    "Stopped",
    "Streaklines",
    "StructuredTopology",
    "Take",
    "TimeDerivative",
    "Trajectories",
    "Transformed",
    "Union",
    "UnstructuredTopology",
    "Values",
    "advect",
    "algorithms",
    "amr_gaussian_pulse",
    "as_polygons",
    "as_polyhedra",
    "average_down",
    "boundary_faces",
    "carry",
    "cell_centers",
    "cell_geometry",
    "cell_ids",
    "cell_quality",
    "check_stop",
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
    "drop_marks",
    "dual_grid",
    "edge_crossing",
    "edge_lengths",
    "entropy",
    "extend_paths",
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
    "for_each",
    "from_nodal",
    "generate_global_ids",
    "ghost_cells",
    "ghost_points",
    "glyphs",
    "gradients",
    "halo_catalog",
    "hcurl_curl",
    "hcurl_value",
    "hdiv_div",
    "hdiv_value",
    "implicit",
    "implicit_values",
    "integrate",
    "interpolate",
    "isovolume",
    "jump",
    "keep_marks",
    "kinds",
    "log_values",
    "magnitude",
    "mask",
    "mask_points",
    "merge_pieces",
    "merge_points",
    "net_flux",
    "orient",
    "outliers",
    "owned_values",
    "perot",
    "point_cloud",
    "point_elevation",
    "point_ids",
    "point_normals",
    "polyhedra",
    "probe",
    "project",
    "rectilinear_grid",
    "remove_ghosts",
    "shapes",
    "shrink",
    "slice",
    "slice_plane",
    "sources",
    "spaces",
    "sph_density",
    "sph_interpolate",
    "spherical",
    "split",
    "statistics",
    "stop_when",
    "stopping",
    "streamlines",
    "subdivide",
    "surface_normals",
    "tangle",
    "tetrahedralize",
    "threshold",
    "threshold_points",
    "to_nodal",
    "transform",
    "triangulate",
    "tubes",
    "uniform_grid",
    "units",
    "update_ghosts",
    "upwind_flux",
    "values_at_centers",
    "visible",
    "voxel_downsample",
    "voxelize",
    "warp",
    "wavelet",
    "world_gradient",
    "world_hessian",
    "world_jet",
]

_ALGORITHM_HELPERS = {
    "edge_crossing": "_common",
    "world_gradient": "gradients",
    "world_hessian": "gradients",
    "world_jet": "gradients",
}


def __getattr__(name):
    if name in algorithms.__all__:
        value = getattr(algorithms, name)
    elif name in _ALGORITHM_HELPERS:
        module = _import_module(f".algorithms.{_ALGORITHM_HELPERS[name]}", __name__)
        value = getattr(module, name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()).union(__all__))
