"""Distribute HCA stores and optional padding work across resident CTAs."""

from aic.problems.hca.postmix import HcaPostmixProblem


def postmix_schedule(p: HcaPostmixProblem, sms, grid=None):
    if (any(type(n) is not int for n in (p.tokens, p.groups, sms)) or type(p.group_major) is not bool
            or (grid is not None and type(grid) is not int) or not 1 <= p.tokens <= 32768 or p.groups not in (4, 8) or sms <= 0
            or (grid is not None and not 1 <= grid <= p.tokens * 4)):
        raise ValueError("invalid HCA Postmix geometry")
    items = p.tokens * 4
    blocks = min(items, sms * 4) if grid is None else grid
    # Distribute stores from adjacent tokens across different quarters
    # for a full 128-row atom in the wide token-major layout.
    stagger = not p.group_major and p.groups == 4 and p.tokens % 32 == 0
    # Avoid another wave solely to clear padding. Each extra CTA
    # clears 128 packed words, i.e. 512 bytes of the last scale atom.
    pad_bytes = (-(p.groups * p.tokens) % 128) * (1024 // p.groups)
    extra = (pad_bytes + 511) // 512
    dedicated = grid is None and blocks == items and items + extra <= sms
    return blocks, extra if dedicated else 0, stagger
