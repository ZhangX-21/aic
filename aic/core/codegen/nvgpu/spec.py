"""GPU kernel output shared by statement emitters and program assembly."""


class KernelSpec:
    def __init__(self, name, text, arrays, grid, block, stmt, smem=0):
        self.name, self.text, self.arrays = name, text, arrays
        self.grid, self.block, self.stmt = grid, block, stmt
        self.smem = smem          # dynamic shared memory bytes (needed above 48 KB)


def kernel_symbol(index: int | str, prefix: str = "") -> str:
    """Accept either a statement ordinal or a symbol already assigned by the caller."""
    name = f"k{index}" if isinstance(index, int) else index
    return f"{prefix}_{name}" if prefix else name
