# Decode graph and timeline tools

Run from the repository root using the Python 3 standard library. The first two are offline read-only. The third defaults to preview only. The shell variables in the example are provided by this run's data. First check [decoding scenarios and validation](examples/eblite-decode.md). Do not treat historical environment tags, graph IDs, or request parameters as current configuration.

## Inspect FX calls

Set `AIC_DUMP_FX` to an independent directory before importing AIC. Compare the full graph, possible split graphs, and module tags in the file header of the same process and number in [Backend](../../../../aic/backend.py). Use [show_module_graph.py](../scripts/show_module_graph.py) to view line numbers, nodes, overload, and identifiable IDs.

```bash
tools=.comate/skills/aic-model-optimize/scripts
python "$tools/show_module_graph.py" "$FX_DUMP"
python "$tools/show_module_graph.py" "$FX_DUMP" --config "$MODEL_CONFIG" --registry "$MODULE_REGISTRY"
```

- Only inventory direct occurrences of `torch.ops.sglang` calls in the text. Model configurations and registries can be omitted. The registry is a JSON array of entries in the same process, such as `{"id":7,"path":"layers.0.attention"}`. Read integer IDs for the fifth parameter of Attention or the third parameter of MLP, or the `module_id` keyword, based on known signatures. Dynamic IDs, aliases, or line breaks require reviewing the original image.
- Only pass `--config` when the model reuses the old EB_lite schedule. Strictly alternate attention and FFN layers in the order of the graph. Infer MLA if `compress_ratios[i] == -2`, otherwise infer HCA. Use `first_k_dense_replace` to distinguish front Dense and back MoE. `inferred_layers` is only for model configuration inference. Use the original call when the local graph, other encodings, or layer order is unclear. Verify with layer registration and runtime evidence.

## Analyze GPU timelines

[decode_trace.py](../scripts/decode_trace.py) reads one rank's Chrome Trace JSON or `.json.gz` file at a time. The file can be an array of events or an object containing `traceEvents`. Only events with `ph=X` for `kernel`, `gpu_memcpy`, and `gpu_memset` are counted, with timestamps and durations in µs. First inventory, then select groups. Each file, rank, baseline, and candidate must be verified separately.

```bash
tools=.comate/skills/aic-model-optimize/scripts
python "$tools/decode_trace.py" "$TRACE"
python "$tools/decode_trace.py" "$TRACE" --device "$DEVICE" --graph-id "$GRAPH_ID" --step-key "$REPLAY_FIELD" --timeline
```

1. `inventory` is grouped by `args.device` and `args["graph id"]`. Use `pid:...` to identify the track when the device field is missing, and display `?` for missing graph IDs. Verify their actual meaning. When multiple ranks are mixed in the same device track, split them by source first. Graph-out copies and other graphs may still be on the critical path.
2. `--step-key` is a unique field in the selected event's `args` that is shared by all events in each replay. If this field is missing, provide a pre-sliced step or use `--gap-us` to split based on the latest end time of all currently launched events. Split only when idle time exceeds the threshold, and validate the count. Without grouping parameters, the entire selected group is treated as a single sample and cannot be directly referred to as a step. `--skip` only skips the already confirmed initial groups.
3. `busy_us` is the sum of event durations. `active_us` is the union of time intervals. `span_us` is the duration from earliest start to latest end. `inventory` counts this group across the entire file. `samples` counts based on selected samples. `median_span_us` is the median of sample spans. Idle and overlap require dependency checks and cannot be directly converted into eliminable latency.

### Optional layer boundaries and roles

The following example is suitable only for verified alternate structures. Replace parameters with the kernel name substring from this occurrence. Retain whole-graph analysis when no reliable markers are present. Do not force layer slicing.

```bash
tools=.comate/skills/aic-model-optimize/scripts
python "$tools/decode_trace.py" "$TRACE" --device "$DEVICE" --graph-id "$GRAPH_ID" \
  --gap-us "$IDLE_US" --layers "$LAYERS" --marker "$MHC_MARKER" \
  --pre-marker "$PRE_MARKER" --role core=hca_core --role late=partial_tile2 --timeline
```

- Only use `--marker` when every Attention and every FFN except the last has a matching boundary kernel. For L layers expect `2L - 1` markers per sample. Choose markers separately for baseline and candidate. If `mhc_ar` changes to `aic_join`, verify the same call boundary before passing each name. Check layer order and type even when counts match. The optional `--pre-marker` identifies the unique marker before the first Attention. Without it, the tool combines the prologue with the first Attention. It always combines the final FFN and tail. If counts or order differ, inspect the unsplit timeline and choose new markers or report only known windows.
- The `windows` are relative to the sample start. `attention.i` and `ffn.i` use the signed difference `delta_us` from the end of the previous token to the start of the next token. Negative values indicate token overlap, retain the value without reporting busy time within the negative window. `marker.i` represents the window where the token itself resides. Each positive window statistics all intersecting events and clips both ends, possibly including work from other streams. Do not use this to determine event ownership or directly sum overlapping windows.
- `--timeline` preserves event names, streams and start and end offsets within the sample. Repeat `--role NAME=SUBSTRING` to enable the timeline and label verified events. Unmatched events get null. Matches to different roles raise an error. Use FX, streams and call relationships to distinguish projections with identical names. Leave ambiguous events unlabeled. Compare original and fused chains at the same layer and step. Subtract the window start for layer-relative offsets. Mark missing roles as unobserved instead of recording 0.
- Identify long-tail steps by comparing the same-layer `median_delta_us` with step-wise `delta_us` to find anomalies. Check the last ready points of each stream in the corresponding samples and their convergence. Compare against the dependencies in [HCA and MLA](../../aic-module/references/examples/decode.md) and report for each rank.

## Optional local profiling

When no trace is available and collection is needed, prioritize existing host entry points. [profile_decode.py](../scripts/profile_decode.py) only supports native services that are running and compatible with the old `/start_profile` and `/generate` request bodies. Check compatibility, impact on other requests, and output directory first. Prepare a synthetic token ID integer array file within the host vocabulary range. Use a new absolute directory accessible by the server.

```bash
tools=.comate/skills/aic-model-optimize/scripts
python "$tools/profile_decode.py" "$SYNTHETIC_IDS" --output-dir "$PROFILE_DIR" --new-tokens 1000 --steps 10
```

Preview does not send requests. Append `--run --port "$PORT"` to the same command only after authorization and condition confirmation. The tool accesses only the local machine. It first requests staged GPU event collection, then issues a non-streaming generation without fixed Prefill waiting. It outputs only the plan and numerical metadata, without saving requests or generated content. Upon exceptions, confirm the server-side collection status to avoid duplicate triggers. Verify input and output lengths, cache, accepted length, actual generated files, stages, and replay counts. This request cannot replace non-collection service pressure testing and output token comparison.
