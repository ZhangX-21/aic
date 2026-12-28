"""Select Q indexer warps for short decode batches."""


def indexer_q_warps(tokens):
    return 4 if 2 <= tokens <= 4 else 8
