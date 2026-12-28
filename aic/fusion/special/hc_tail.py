"""Imported four-stream head followed by a weighted last-axis RMSNorm."""
from aic.policy import hc_tail_enabled
from ..registry import Priority, fuse


@fuse(pattern=("mhc_head", "rms_norm"), optional_prefix=("mhc_post",),
      kind="mhc_tail", priority=Priority.SPECIAL)
def tail(groups, ctx):
    rms = groups[-1]
    return (hc_tail_enabled() and ctx.trace is not None and len(rms.results) == 1
            and ctx.attr(rms, "weighted") == "true" and ctx.attr(rms, "normalized_rank") == "1"
            and ctx.attr(rms, "eps") is not None)
