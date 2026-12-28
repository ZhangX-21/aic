"""SM100 split-KV configurations measured on the decode path."""


def tuned_decode(info):
    # 16 head tiles and 16 partitions avoid excess combine traffic on these shapes.
    if (info.B, info.H, info.S) in {(2, 16, 1024), (1, 128, 2048)}:
        return 16, 3, 16
    return None
