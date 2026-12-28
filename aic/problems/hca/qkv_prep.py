from dataclasses import dataclass


@dataclass(frozen=True)
class QkvPrepProblem:
    tokens: int
    hidden: int
    stride: int
    page_size: int = 256


def page_bytes(bits):
    return -(-584 * (1 << bits) // 576) * 576


PAGE_BITS = 8
PAGE_BYTES = page_bytes(PAGE_BITS)
