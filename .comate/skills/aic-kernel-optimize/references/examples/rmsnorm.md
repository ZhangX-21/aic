# RMSNorm memory access and occupancy

Follow the [operator example](../../../aic-operator/references/examples/rmsnorm.md) to fix BF16 inputs and weights, FP32 statistics and output error bounds. Keep the implementation contract identical. For `M=1024, H=4096` the minimum logical traffic is `4MH+2H = 16,785,408 B`, counting one read of the weights for the entire problem. Reading weights once per block increases L2 requests. Do not report minimum bytes as measured DRAM traffic.

## Control variables

In the repository root, prepare according to the [shared environment](../../../aic-compiler-design/references/rules.md). Use the [operator script](../../../aic-operator/scripts/operator_cases.py) to compare row normalization switch and per-thread tiling in a separate process. Output includes the actual kernel name, plan, numerical match, and CUDA Graph replay time.

```bash
op=.comate/skills/aic-operator/scripts/operator_cases.py
out=$(mktemp -d)
unset AIC_ROW_CHUNKS AIC_ROWNORM
python "$op" rmsnorm --cuda --dump "$out/default" --bench 3
AIC_ROWNORM=0 python "$op" rmsnorm --cuda --dump "$out/separate" --bench 3
AIC_ROW_CHUNKS=4 python "$op" rmsnorm --cuda --dump "$out/chunks4" --bench 3
```

1. Confirm whether the specific plan changes with the switch. If the candidates are the same, do not attribute it to the switch. Verify against [offline assembly](../profiling.md) one by one. Calculate whether actual reads, writes, and launches are reduced.
2. In the historical B200 example, preloading weights unrelated to reduction barriers improved short row batch performance. Re-test to confirm no dependencies and no aliasing, then check load emission location, waiting, and register lifetime. If occupancy drops, compare with delayed loading schemes.
3. Compare the denominator after cache flush with that under warm cache. Check `7×128`, `7×1025`, and representative long rows, respectively validating sparse grid, tail, and steady state. Record error, visible rounding, and adjacent rejection in [reduction validation](../../../aic-operator/references/validation.md).
