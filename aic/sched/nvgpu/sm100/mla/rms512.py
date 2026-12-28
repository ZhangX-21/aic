"""Select load width for 512-element RMS normalization."""


def rms_load_words(rows):
    # Wider loads cut the number of memory requests for larger decode batches.
    return 8 if rows >= 6 else 4
