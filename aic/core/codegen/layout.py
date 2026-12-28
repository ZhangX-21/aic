"""Tensor layouts shared by graph import and code generation. Strides are in elements."""

from dataclasses import dataclass
from enum import Enum, auto


class AccessKind(Enum):
    CONSTANT = auto()
    SCALAR = auto()
    BROADCAST = auto()
    VECTOR = auto()


@dataclass(frozen=True)
class OperandAccess:
    kind: AccessKind
    alignment: int | None = None


@dataclass(frozen=True)
class StatementAccess:
    """Input order matches the fused statement, including scalar operands."""

    width: int
    inputs: tuple[OperandAccess, ...]
    output: OperandAccess


def contiguous_strides(shape):
    """Compute dense row-major strides, starting with unit stride on the last axis."""
    result = []
    stride = 1
    for dim in reversed(shape):
        result.append(stride)
        stride *= dim
    result.reverse()
    return result


def strides(arr):
    """Return a copy of the explicit strides or infer them from the array shape."""
    return contiguous_strides(arr.shape) if arr.strides is None else list(arr.strides)


def canonical_strides(shape, strides):
    """Ignore strides of singleton dimensions and represent a dense layout with None."""
    dense = contiguous_strides(shape)
    normalized = [
        default if size == 1 else int(step) for size, step, default in zip(shape, strides, dense)
    ]
    return None if normalized == dense else normalized
