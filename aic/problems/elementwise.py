"""Logical iteration domain of a fused Poly statement."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ElementwiseProblem:
    bounds: tuple[int, ...]
    parallel: tuple[int, ...]
    input_types: tuple[str, ...]
    output_type: str | None
    transposed_input: bool = False

    def __post_init__(self):
        for values, kind in ((self.bounds, int), (self.parallel, int), (self.input_types, str)):
            if type(values) is not tuple or any(type(v) is not kind for v in values):
                raise TypeError("expected tuples of integer axes, extents and scalar type names")
