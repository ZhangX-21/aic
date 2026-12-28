"""SM100 row parallelism and prefetch distances for embedding and quantization."""


def split_embedding(problem, max_width):
    # Only split rows for the measured four-stream decode shapes.
    return (problem.copies == 4 and max_width == 8
            and (problem.tokens, problem.columns) in {(1, 4096), (7, 2048)})


def quant_options(packs, count):
    pdl, prefetch = True, 0
    default = min(8, count)
    # For seven packs, matching a row avoids division and partial CTAs.
    # In the L2-resident regime, waiting at grid entry costs more than
    # the launch overlap saves on these non-power-of-two rows.
    if packs == 7 and count < 131072:
        default = 7
        pdl = count < 16384
    elif count >= 16384 and count % 8:
        pdl = False
    if count >= 131072 and packs in (7, 8, 16):
        # Short lookahead for row-sized CTAs, deeper for two CTAs per row.
        prefetch = 256 if packs == 16 else 4
        default = min(8, packs)
    return default, pdl, prefetch
