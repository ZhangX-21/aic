"""Inspect the current B200 FP8 ranking and validate its selected schedule offline."""
import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shape", type=int, nargs=3, metavar="DIM", help="M N K")
    parser.add_argument("--scales", choices=("tensor", "row", "block"), default="tensor")
    args = parser.parse_args()
    if min(args.shape) <= 0:
        parser.error("Dimensions must be positive")
    root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(root))
    from aic.core.codegen.nvgpu.matmul.tcgen05.fp8_lowering import validate_fp8
    from aic.core.codegen.nvgpu.matmul.tcgen05.storage import pair_storage, single_storage
    from aic.core.errors import PolyUnsupported
    from aic.sched.nvgpu.sm100.matmul import fp8_cost
    from aic.sched.nvgpu.sm100.matmul.fp8 import fp8_schedule
    from aic.sched.nvgpu.target import B200

    block = args.scales == "block"
    rank = fp8_cost.rank_fp8_block if block else fp8_cost.rank_fp8
    print("B200 predictions only (no launches), ISL candidates before overrides")
    for rate, (group, bn, stages), info in rank(*args.shape):
        print(f"{rate:8.1f} TFLOP/s  group={group} BN={bn} stages={stages} "
              f"blocks={info['blocks']} model_bytes={info['traffic_bytes']}")
    m, n, k = args.shape
    try:
        schedule, pairs = fp8_schedule(dict(M=m, N=n, K=k, scales=args.scales), B200.sms)
        validate_fp8(schedule, (m, n, k), args.scales)
    except PolyUnsupported as error:
        parser.exit(2, f"Rejected: {error}\n")
    print(f"Selected group={schedule.cta_group} tile={schedule.tile} stages={schedule.stages} pairs={pairs}")
    if schedule.cta_group == 2:
        print(pair_storage(schedule.tile[1], schedule.stages, block))
    elif schedule.cta_group == 1:
        print("Single CTA scratch and total shared bytes:", single_storage(schedule.tile[1], schedule.stages))


if __name__ == "__main__":
    main()
