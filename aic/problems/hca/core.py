"""Trusted V4 cache geometry for the ordinary six-token TP4 path."""
from dataclasses import dataclass


# Window page size, compressed page size and compressed index capacity.
DEFAULT_LAYOUT = (128, 64, 1024)
FLASH_LAYOUT = (256, 2, 1088)


@dataclass(frozen=True)
class CoreProblem:
    window_pages: int
    window_stride: int
    extra_pages: int
    extra_stride: int
    layout: tuple[int, int, int] = DEFAULT_LAYOUT

    def __post_init__(self):
        if (type(self.layout) is not tuple or any(type(x) is not int for x in self.layout)
                or self.layout not in (DEFAULT_LAYOUT, FLASH_LAYOUT)):
            raise ValueError("unsupported HCA page sizes and compressed index capacity")

    @property
    def scale(self):
        """Fixed attention scale shared by import and physical binding."""
        return 512 ** -0.5

    @property
    def tiles(self):
        return 2 + self.layout[2] // 64
