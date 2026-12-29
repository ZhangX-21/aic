# MLA Indexer binding, caching and fallback

From [module integration](../implementation.md#check-existing-modules-against-real-calls) confirm MLA has taken the selected operator path. Internal pure graph selection and emission are shown in [K/Q fusion case](../../../aic-fusion/references/examples/indexer.md). Formulas and rounding are in [row operator](../../../aic-operator/references/row-operators.md#independent-computations-in-indexer).

## Ownership of K writes

After the low-latency, input and warmup checks in `aic_mla_attention` in [mla.py](../../../../../aic/module/mla/mla.py), a nonempty `AIC_MLA_OPS` selects [mla_ops.forward_selected](../../../../../aic/module/mla/mla_ops.py). The K stream splits the projection result into key and head_gate and calls `indexer._fused_k_prepare_and_store`. When `kstore` is selected and the target exists, the [framework adapter](../../../../../aic/integration/sglang/mla.py) temporarily replaces SGLang's `fused_k_indexer_norm_rope_store`. Both implementations update only the specified slots. Preserve head_gate, all other slots and the stream dependencies of subsequent readers.

[IndexerKStore.bind](../../../../../aic/module/mla/indexer_k.py) during warmup passes five pure inputs to `prepare_graph(eps)`, explicitly launching the computation region. cache, loc, and page length are not included in mathematical formulas. Static ranges are determined by [supports_indexer_k](../../../../../aic/sched/nvgpu/sm100/mla/indexer_k.py).

| Boundary | Conditions and Behavior |
|---|---|
| Module Initial Screening | Page length 64, Hadamard and NeoX are both enabled, no additional keywords, check partial types, shapes, and layouts. If not passed, enter the rejection branch below. Only take over int64 loc. Record match only after AIC launch succeeds |
| Independent Packaging and Scheduling | Current CUDA device compute capability 10.0, non-empty strided tensors, no negative strides. BF16 key [M,128], M=1…8, last axis stride 1, row stride in elements ≥128 and multiple of 4, first address 8 B aligned. eps converted to float is in [1e-38,1], page length P ∈ {32,64,128} |
| Other input guarantees and caller assurance | Other tensors are contiguous. FP32 weights, biases [128], and frequency table [L,64] are aligned to 16 B, 0 < L ≤ 2³¹. int64 positions and loc [M] are aligned to 8 B. uint8 cache [N,132P] is aligned to 4 B and does not overlap with any inputs. Caller assures positions are ready and in [0,L), loc is in [0,NP) and unique. Wrapper does not read device index values for checks |

For M=2, row stride 192, eps=1e-6, P=64 and `loc=[63,64]`, the rows span two pages. Inspect `mla_indexer_k` in the [K emitter](../../../../../aic/core/codegen/nvgpu/sm100/mla/indexer_k.py). The launcher enables PDL and passes key, cache, loc, weight, bias, frequencies and positions in that order. It reads positions before waiting for dependencies. Cache bindings by device, current stream, row count, stride, frequency table length, page length, eps, chip and policy. Warm up on the replay stream before capture, retain the instance and recapture if addresses change.

## Capture and rejection paths

First distinguish the outer attention from the inner Indexer. The two checks occur at different locations.

| Stage | Number of Original Call Handles |
|---|---|
| Outer `aic_mla_attention` | The selected operator branch checks `_WARM_OPS` at capture time. If there is no matching warmup record for the current layer, stream combination, row count, operator selection, or configuration, the entire attention falls back to the original call before entering the adapter |
| When entering K or Q adapter | If the corresponding binding is missing during capture, `bind` returns `None`. K's `try_store` returns False. The adapter performs the original K write or Q dual output call once by default, without replaying the outer attention. |
| Enable `AIC_MLA_STRICT=1` | If `kstore` or `qidx` is selected above and the adapter rejects, [mla_ops._note](../../../../../aic/module/mla/mla_ops.py) raises a `RuntimeError` before calling the original function. The original K or Q call count is zero here |
| Direct call to standalone wrapper | `IndexerKStore.__call__` and `IndexerQ.__call__` have no framework callbacks and raise `LinalgUnsupported` when unbound |

Address, aliasing, or layout safety issues may cause direct errors during binding. When K is taken over and warmed up, only page kernels are emitted. No retries are performed during committed writes. Preparation kernels cannot be executed before replaying the entire library call.

## Check the entire cache against the reference

Run two copies of the original library and candidate with the same random initial cache. Compare the entire cache byte by byte in 64-byte pages. For 32 and 128, rearrange the original library's codes and scales by logical slots. Let `page, slot = divmod(loc, P)`. The first byte of the page is at `page * 132 * P`. Place all codes first, then all scales within the page. The following pure Python check covers two full pages, verifying equivalence with kernel bitwise operations, no slot overlaps, and no gaps.

```python
def offsets(loc, page_size):
    page, slot = divmod(loc, page_size)
    base = page * 132 * page_size
    return base + 128 * slot, base + 128 * page_size + 4 * slot

for p in (32, 64, 128):
    used = set()
    for loc in range(2 * p):
        code, scale = offsets(loc, p)
        base = (loc >> (p.bit_length() - 1)) * 132 * p
        assert code == base + ((loc << 7) & (128 * (p - 1)))
        assert scale == base + 128 * p + ((loc << 2) & (4 * (p - 1)))
        used.update(range(code, code + 128))
        used.update(range(scale, scale + 4))
    assert used == set(range(2 * 132 * p))
    assert offsets(p - 1, p)[1] + 4 == offsets(p, p)[0]
assert offsets(63, 64) == (8064, 8444)
assert offsets(64, 64) == (8448, 16640)
```

Use the [performance model](../../../aic-kernel-optimize/references/performance-model.md) for the entire chain. Assume each row reads a different frequency row and the weights and bias are read once. The minimum logical traffic is `1024 + M × (256 + 16 + 256 + 132)` B for the key, two indices, frequencies and stores. Counting each FMA as two FLOPs and each division as one, and ignoring rsqrt, reciprocals, comparisons and conversions, each row costs about 2242 FLOPs (897 for LayerNorm, 192 for rotation, 1024 for normalized Hadamard and 129 for quantization). At M=8 this gives 6304 B and 2.85 FLOP/B. At an assumed 8 TB/s, moving the data alone would take about 0.79 ns, excluding launch and memory access latency. With only 8 useful warps, check launch overhead, dependency chains and parallelism. Materializing the prepared results in global memory adds `264M` B and extra launches.

## Both Q outputs and argument order

[IndexerQ.bind](../../../../../aic/module/mla/indexer_q.py) receives `(q, weight, frequencies, positions)` and passes them to the composite graph in the order `(q, frequencies, positions, weight)`. Verify Q is contiguous, weight last axis stride is 1, frequencies and positions are contiguous with valid positions. Check [mla_ops._prepare_indexer_q](../../../../../aic/module/mla/mla_ops.py) `qidx` selection. On miss, distinguish default, strict, and independent entry as per the table above.

## Validation on hardware

The `test_indexer_call_boundary` and `test_indexer_q_strided_positions` in [caller testing](../../../../../tests/codegen/test_mla_selection.py) check rejections and original calls under default mode. Strict mode tests exceptions and zero original calls. Real hardware tests cross-page, non-contiguous rows, misaligned addresses, repeated calls, and capture replay. After modifying [offline strategy](../../../aic-fusion/references/examples/indexer.md#offline-search-and-performance-criteria), rebind and warm up. Compare results of full cache, Q, and call counts of each branch separately.
