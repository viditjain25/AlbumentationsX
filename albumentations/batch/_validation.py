"""Shared scalar argument validators for batch sampling."""

from __future__ import annotations

import math

import numpy as np
import torch


def scalar_int(value: object, name: str) -> int:
    """Validate and convert an integer scalar parameter without advancing any RNG."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, not a bool.")
    if isinstance(value, int):
        return value
    if isinstance(value, np.integer) and not isinstance(value, np.bool_):
        return int(value)
    if isinstance(value, np.ndarray):
        if value.ndim == 0 and value.dtype.kind in "iu":
            return int(value.item())
        raise ValueError(f"{name} must be a scalar integer.")
    if isinstance(value, torch.Tensor):
        if value.ndim == 0 and not value.is_floating_point() and not value.is_complex() and value.dtype != torch.bool:
            return int(value.item())
        raise ValueError(f"{name} must be a scalar integer.")
    raise ValueError(f"{name} must be an integer.")


def scalar_float(value: object, name: str, *, allow_nan: bool = True) -> float | np.longdouble:
    """Validate and convert a real scalar parameter (including 0-d arrays/tensors) to a scalar number."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a real scalar, not a bool.")
    if isinstance(value, (float, int)):
        result: float | np.longdouble = float(value) if isinstance(value, float) else value
    elif isinstance(value, torch.Tensor):
        if value.ndim == 0 and not value.is_complex() and value.dtype != torch.bool and not value.requires_grad:
            result = float(value.item())
        else:
            raise ValueError(f"{name} must be a real scalar without gradients.")
    elif isinstance(value, (np.ndarray, np.generic)) and value.ndim == 0 and value.dtype.kind in "biuf":
        if value.dtype.kind == "b":
            raise ValueError(f"{name} must be a real scalar, not a bool.")
        result = value.item()
    else:
        raise ValueError(f"{name} must be a real scalar.")
    if not allow_nan and math.isnan(result):
        raise ValueError(f"{name} must be a non-NaN real scalar.")
    return result


def scalar_range(bounds: object, name: str) -> tuple[float | np.longdouble, float | np.longdouble]:
    """Validate a two-element sequence of real scalars."""
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError(f"{name} must be a (min, max) pair of real scalars.")
    return scalar_float(bounds[0], f"{name}[0]"), scalar_float(bounds[1], f"{name}[1]")
