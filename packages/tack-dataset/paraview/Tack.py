# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "tack-core[cpu]>=0.9",
#   "tack-dataset>=0.9",
# ]
# [tool.paraview.optional]
# cuda = ["tack-core[cuda]>=0.9"]
# hip = ["tack-core[hip]>=0.9"]
# metal = ["tack-core[metal]>=0.9"]
# ///
"""Tack's filters in ParaView, every one at one go.

Load this file as a plugin (Tools > Manage Plugins > Load New, or
``PV_PLUGIN_PATH``) in a ParaView whose Python has Tack: start ParaView with
``--venv`` (or ``PV_VENV``) naming an environment with ``tack-dataset`` in it,
made with ``pvpython -m paraview.envs create``. The block above declares the
packages, with the GPU backends' as optional groups, for a ParaView whose
plugins can declare theirs. The filters themselves are made by
``tack.interop.paraview`` from the installed Tack, so a newer Tack brings its
filters without a new copy of this file. They are in the Filters menu's Tack
category.
"""

from tack.interop.paraview import *  # noqa: F403

paraview_plugin_name = "Tack"
paraview_plugin_version = "0.9"
