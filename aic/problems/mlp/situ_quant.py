"""Decode SiTU with MXFP8 groups of 32."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SituQuantProblem:
    rows: int
    hidden: int = 3584
    return_activation: bool = False
    fast_activation: bool = False

    def validate(self):
        if (type(self.rows) is not int or self.rows <= 0
                or type(self.hidden) is not int or self.hidden <= 0 or self.hidden % 32
                or type(self.return_activation) is not bool or type(self.fast_activation) is not bool):
            raise ValueError("SiTU requires positive rows and complete MXFP8 groups")
