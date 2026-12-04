# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``tack_expr``, the field expressions' former package: ``tack.expr`` under its old
name, which warns once per importing line (``TackDeprecationWarning``)."""

import sys
import warnings

import tack.expr
from tack._deprecation import TackDeprecationWarning
from tack.dataset._deprecations import TACK_EXPR

# Two levels up is the importing line: the import system's own frames are skipped.
warnings.warn(TACK_EXPR.message, TackDeprecationWarning, stacklevel=2)
sys.modules[__name__] = tack.expr
