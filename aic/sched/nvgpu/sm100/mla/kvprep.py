"""Assign independent 128-element quantization groups to decode warps."""


def schedule_kvprep(tokens):
    # Each row has four independent 128-value quantization groups after
    # the normalization and rotation warps meet at the shared barrier.
    if not 1 <= tokens <= 8:
        raise ValueError("expected a decode batch")
    return 512 // 128
