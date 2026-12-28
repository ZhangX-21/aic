"""Supported decode batch sizes for the WK projection."""


def supports_wk_rows(rows):
    return type(rows) is int and rows in (1, 3, 4, 5, 6, 7, 8)
