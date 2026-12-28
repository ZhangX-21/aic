"""Groupwise E4M3 conversion with four UE8M0 scales per output word."""

from dataclasses import dataclass

from aic.core.dtypes import bfloat16, float8_e4m3fn, int32


def scale_strides(tokens):
    """Four-row padding keeps every column of packed scales 16-byte aligned."""
    return (1, (tokens + 3) // 4 * 4)


@dataclass(frozen=True)
class GroupQuantProblem:
    tokens: int
    columns: int
    input_type: str = bfloat16
    code_type: str = float8_e4m3fn
    scale_type: str = int32

    @property
    def packs(self):
        return self.columns // 512
