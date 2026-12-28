"""Logical tensor edges. Family comes from Lower, never infer a transform from shape alone."""
from enum import Enum, auto


class AxisRelation(Enum):
    IDENTITY = auto()
    BROADCAST = auto()
    REDUCE = auto()
    TRANSFORM = auto()
    INDIRECT = auto()
    UNKNOWN = auto()


def relation(source, result, consumer):
    """Classify a tensor operand relative to the consumer's logical iteration space."""
    if consumer == "transform":
        return AxisRelation.TRANSFORM
    if consumer == "gather":
        return AxisRelation.INDIRECT
    if consumer == "reduction":
        return AxisRelation.REDUCE
    if consumer != "elementwise" or any(d < 0 for d in (*source, *result)):
        return AxisRelation.UNKNOWN
    if tuple(source) == tuple(result):
        return AxisRelation.IDENTITY
    if len(source) <= len(result) and all(a == 1 or a == b for a, b in zip(reversed(source), reversed(result))):
        return AxisRelation.BROADCAST
    return AxisRelation.UNKNOWN
