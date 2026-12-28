"""Round metadata work to whole warps."""


def schedule_window(window):
    # The same block also maps one indexer length per thread.
    return 32 * ((window + 31) // 32)
