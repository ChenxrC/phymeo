"""Explicit pytest parameters for runs that construct a TYX device backend."""

import pytest

TYX_CUDA = pytest.param("cuda", marks=(pytest.mark.tyx, pytest.mark.cuda))
TYX_MODES = (pytest.param("interpret", marks=pytest.mark.tyx), TYX_CUDA)
