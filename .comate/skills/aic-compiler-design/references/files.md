# AIC source file index and ownership

This index describes the **current source tree**. Paths are relative to the repository root. Search by directory or filename. The third column lists only definitions in that file. Consult the source for exports, constants and dynamic bindings. [check_map.py](../scripts/check_map.py) checks paths and symbols. Verify call relationships at the actual entry point. Use [source layout and dependencies](source-layout.md) to decide where new or extracted code belongs, then update this index.

## Where to add code

| Change intent | First check | Boundary |
|---|---|---|
| Framework operator FX import | `aic/importer/quant.py`, `aic/importer/registry.py` | The framework owns the schema. Bind existing computations with full overload. Fall back to the original graph if there is no match. |
| Refactor, fusion, or epilogue | `aic/backend.py`, `aic/importer/reinplace.py`, `aic/fusion/`, `aic/core/codegen/nvgpu/epilogue/` | Handle graph replacement, validity checking, and actual writeback separately. |
| New logical problems or control options | `aic/problems/`, `aic/sched/select.py` | Organize logical contracts by [Problem ownership](../SKILL.md#problem-ownership). Put call permissions and overrides in options. |
| Adjust SM100 Tile threshold or model policy splitting | `aic/sched/nvgpu/sm100/` | Distinguish shared compute family and component-specific policies according to [Schedule directory ownership](../SKILL.md#schedule-ownership). The table below lists the actual source code paths. |
| Bind physical plan | Compute lowering.py or plan.py in the operator family | Split geometry and shared memory based on [plan ownership](backend-plan.md). |
| Adjust TCGen05 layout or emission process | `aic/core/codegen/nvgpu/matmul/tcgen05/` | Backend lowering binds the selected strategy to a physical plan. Code generation emits code according to the plan. |
| Reuse TMEM or add new NVVM instructions | `aic/core/codegen/nvgpu/sm100/tcgen05_gemm_ops.py`, `aic/core/dialects/nvvm.py` | Multi-instruction collaborative code generator, single instruction dialect. Only one template is retained when in use. |
| Organization and resource binding | `aic/module/`, `aic/targets/nvgpu/program.py`, `aic/targets/nvgpu/runtime.py` | The module holds cross-step state. The program organizes kernel order. The runtime handles compilation and launch. |

## Distinguishing directories with the same name

Trace the actual implementation from the caller along import, registration, and binding. Device code, optimization, and launch are in targets/. Emitters and physical plans are in core/codegen/. First check if the call goes through a graph program, specialized wrapper, or library before deciding the scope of modifications. Identical filenames do not guarantee equivalent paths. Routing is described in [dispatch guidelines](dispatch.md), and validation methods are in [verification guidelines](rules.md).

## `aic`

**Responsibility**  Organize a compilation from FX graph to callable object, coordinating graph modification, import, partitioning, and fallback.

**Ownership boundary**  Keep the root package with public interfaces, cross-stage compilation entry points, and global policies. Each stage's actual entry points are shown in [source code layout](source-layout.md).

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Loads compiler APIs lazily to avoid framework initialization when importing logical problems | `__getattr__` |
| `backend.py` | Loads lazy SGLang resolvers, exposes the torch.compile backend and isolates FX rewrites, whole-graph compilation, partition installation based on binding results and fallback to the original graph | `compile_fused`, `_fw_compiler`, `_compile_regions`, `_compile`, `_AicSupport`, `_compile_partitions`, `_partition_runs`, `_rewrite`, `module_tag` |
| `policy.py` | Parses eager and compile lists, source file filters and module processing modes | `is_eager`, `describe`, `module_mode`, `describe_modules`, `_split` |

## `aic/core`

**Responsibility**  Provide shared scalars, type mapping, and low-level compilation components.

**Ownership boundary**  Cross-stage scalar definitions are in dtypes.py, and MLIR composite type constructions are in codegen/dtypes.py.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Defines the package boundaries for IR, problem description, instruction, and generation layers | — |
| `dtypes.py` | Defines scalar type names and the floating-point width table `FLOAT_WIDTHS` shared by Dialect, Importer, Problem and Codegen | `check_integer_type` |
| `implementations.py` | Selects a binding implementation based on semantics, backend, and calling convention | `ImplementationRegistry` |
| `statement_lowering.py` | Resolves read-only slices to bases and offsets, analyzes accesses and consumers and inlines eligible elementwise statements | `resolve_views`, `fuse_elementwise`, `plain_operands`, `inline_pointwise_chain`, `_fusable`, `statement_arrays`, `fill_before`, `_inline` |
| `contraction.py` | Checks standalone matrix multiplication graphs and matches inputs and iteration axes for ordinary and batched contractions | `match_standalone_matmul`, `matmul_epilogue_for`, `epilogue_extras`, `match_contraction`, `match_batched_contraction` |
| `linalg.py` | Extracts Linalg access maps, scalar bodies, initial values and output bindings for Poly and Direct, including parameter positions and storage relationships for views | `extract`, `Program`, `ComputeGroup`, `Array`, `Stmt`, `Operand` |
| `rope.py` | Shares interleaved rotation component math between tensor semantics and packed implementations | `rotate_components` |
| `semantics.py` | Validates import results against annotated data flow and records implementation choices | `verify_program`, `verify_import`, `verify_module`, `reference_program` |
| `errors.py` | Defines the shared rejection exception and PolyUnsupported alias without compilation dependencies | `LinalgUnsupported` |

## `aic/core/codegen`

**Responsibility**  Convert statements and schedules to IR, reuse constants, layouts, packing, and GPU construction tools.

**Ownership boundary**  Place generation logic effective for multiple targets here. Enter nvgpu when depending on NVIDIA operations.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Defines the boundary between shared code generation and hardware subpackages | — |
| `builder.py` | CodegenBuilder manages typed parameters, constants, and regions | `CodegenBuilder` |
| `constants.py` | Collects and emits constants before the function body using a shared naming scope | `ConstantBuilderMixin`, `_ConstantPool` |
| `dtypes.py` | Combines vector, LLVM struct, pointers, memref, and address spaces | `llvm_struct`, `vector`, `pair_storage_type`, `f32_hex`, `memref_type` |
| `gpu.py` | Shares GPU constructor and thread block coordinates | `GPUBuilderMixin`, `GPUBuilder` |
| `isl_ast.py` | Looks up computation and memory access by statement name and emits CPU and GPU IR for ISL loops, conditions and statement instances | `IslEmitter`, `_expr`, `_vector_statement` |
| `layout.py` | Computes contiguous strides and canonical layout | `contiguous_strides`, `strides`, `canonical_strides`, `AccessKind`, `OperandAccess` |
| `packing.py` | Packs, unpacks and reinterprets bits while preserving lane order | `pack_pair`, `words`, `as_float`, `bf16_halves`, `packed_bf16` |
| `statement.py` | Rebinds SSA values for extracted statements while preserving types and attributes | `StatementEmitter` |

## `aic/core/codegen/cpu`

**Responsibility**  Emit CPU function and output copy.

**Ownership boundary**  Reuse shared ISL emitter, scheduling and execution organized by CPU backend.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Generates CPU function and output copy | — |
| `emit.py` | Binds CPU Poly arguments, temporaries and output copies, passing statements and scalar access patterns to the shared ISL emitter | `emit_function`, `_scalar_access` |

## `aic/core/codegen/nvgpu`

**Responsibility**  Generate the GPU kernel and module according to the selected plan, describing parameters and launch geometry.

**Ownership boundary**  The physical plan, generator, and kernel outputs of the compute family belong here. Direct dispatch, optimization, and runtime are placed in `targets/nvgpu/`.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Defines the scope of GPU kernel generation and instruction mechanisms | — |
| `spec.py` | Defines the symbol, argument order, launch geometry, and shared memory for the graph kernel | `KernelSpec`, `kernel_symbol` |

## `aic/core/codegen/nvgpu/attention`

**Responsibility**  Select and validate the attention backend, generate split-KV computation and merge kernels.

**Ownership boundary**  Bind the AttentionPlan and emit MLIR. Compile and device-bind to targets/nvgpu/attention/.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Defines the scope of attention backends and physical plans | — |
| `lowering.py` | Selects the attention backend from the scheduled instruction | `select_backend`, `lower_schedule`, `lower_attention` |
| `constraints.py` | Checks input indices, scales, shapes and types for decode | `validate_attention` |
| `mma_sync.py` | Fixes the target chip and partition policy, checks capacity and organizes two-stage emission | `AttentionPlan`, `lower`, `emit` |

## `aic/core/codegen/nvgpu/common`

**Responsibility**  Provide KernelBuilder, memory access, registers, and PTX tools for different CUDA operators.

**Ownership boundary**  At least semantically usable across operators. Place partitioned views required only by GEMM in matmul/common.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Exposes shared NVIDIA kernel construction components | — |
| `constraints.py` | Validates CUDA three-dimensional grid launch, integer dimensions, and boolean flags | `checked_grid`, `require_integers`, `require_flags` |
| `indexer.py` | Shares NeoX, Hadamard and E4M3 transforms and packing | `indexer_transform`, `pack_indexer_codes` |
| `intrinsics.py` | Combines target conversions, paired operations and FTZ math instructions | `bf16x2`, `ftz_max`, `ftz_min`, `fma_f32x2`, `ceil_ftz` |
| `kernel.py` | KernelBuilder constructs thread blocks, synchronization, and GPU module | `KernelBuilder`, `module`, `kernel_module_text` |
| `memory.py` | Handles address spaces, shared memory layouts, byte addressing and aligned accesses | `MemoryMixin`, `load_aligned_shared`, `store_aligned_shared`, `byte_offset` |
| `ptx.py` | Emits inline PTX, rewrites Tensor Map parameters by entry point and limits load hints to selected parameters | `PtxMixin`, `tensor_map_param`, `finalize_kernels`, `_hint_loads`, `_registers` |
| `reduction.py` | Implements FP32 warp and block reductions | `identity`, `combine`, `warp_reduce`, `block_reduce` |
| `registers.py` | Reads NVIDIA special registers | `RegisterMixin` |
| `ue8m0.py` | Shares scaling and BF16-to-E4M3 encoding for groups of 128 elements | `group_max`, `exponent`, `encode_pairs` |

## `aic/core/codegen/nvgpu/epilogue`

**Responsibility**  Bind the main computation output to existing epilogue and organize register writeback.

**Ownership boundary**  Prefer the native output path for single operator cases.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Exposes shared fused writeback entry points | — |
| `elementwise.py` | Binds main computation results and extra inputs to an elementwise epilogue | `epilogue_inputs`, `emit_epilogue` |
| `matmul.py` | Uses MatmulEpilogue to validate output accesses, choose widths and bind register writeback | `MatmulEpilogue`, `_Writeback` |
| `reduction.py` | Applies the normalization epilogue to each thread's vector | `normalize_lanes` |

## `aic/core/codegen/nvgpu/generic`

**Responsibility**  Map the rule element-wise and broadcast statements to a regular GPU kernel.

**Ownership boundary**  Reuse prioritizes identical iterations and access semantics. Specifically identify patterns across the entire graph for templates or architecture directories.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Generates the GPU computation entry point | — |
| `broadcast.py` | Determines contiguous width, broadcasting and eligibility for vector access | `max_contiguous_width`, `contiguous_width`, `max_vector_width`, `vector_width` |
| `elementwise.py` | Extracts the logical elementwise problem, maps parallel statements to threads and vectors and generates kernels | `extract_elementwise`, `gen_elementwise`, `_thread_ast`, `_emit_kernel`, `emit_elementwise` |
| `elementwise_lowering.py` | Checks elementwise iteration domains, parallel dependencies and access widths to derive launch layouts and identify parameters suitable for streaming loads | `ElementwisePlan`, `lower_elementwise`, `launch_geometry`, `legal_width`, `_access`, `_streaming_params` |
| `embedding_lowering.py` | Defines and validates the embedding launch layout | `EmbeddingPlan`, `lower_embedding`, `lookup_width` |
| `group_quant_lowering.py` | Validates grouped quantized buffer and binds launch geometry | `GroupQuantPlan`, `lower_group_quant` |
| `rope_lowering.py` | Binds the vector access width for RoPE and normalization variants | `RopePlan`, `lower_rope` |
| `operands.py` | Describes matched operands for quantization, rotation and table lookup | `GroupQuantMatch`, `RopeMatch`, `EmbeddingMatch` |

## `aic/core/codegen/nvgpu/matmul`

**Responsibility**  Organize matrix multiplication compilation from the selected schedule to the backend plan, then assemble the kernel and bindable program description.

**Ownership boundary**  Keep planned emission and product definitions. Place dispatch, timing, and resource binding in targets/nvgpu/matmul/.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Defines the CUDA matrix multiplication compiler and instruction backend boundaries | — |
| `compiler.py` | Generates GEMM main, padding, partitioning and reduction artifacts for a given schedule | `emit_program` |
| `contraction.py` | Builds a problem from statements and converts operands and artifacts to KernelSpec | `contraction_problem`, `emit_contraction` |
| `geometry.py` | Describes logical clusters, standalone grids and shared capability checks in CudaGeometry | `CudaGeometry` |
| `kernel.py` | Defines tensor graph bindings, initial output requirements and multi-stage emission signatures, serializing data only | `MatmulKernel`, `MatmulProgram` |
| `lowering.py` | Binds instruction backends and checks Matmul grids, resources and Split-K reduction plans against resolved physical layouts | `BackendPlan`, `SplitReductionPlan`, `validate_workspace_parts`, `checked_matrix_shape`, `plan_split_reduction`, `select_backend`, `lower_schedule`, `checked_tile`, `smem_bytes`, `blocks_per_sm`, `validate_resources`, `validate_explicit` |

## `aic/core/codegen/nvgpu/matmul/common`

**Responsibility**  Shared GEMM boundary memory accesses, input padding, CTA internal tiling, and workspace reduction.

**Ownership boundary**  Ensure consistent K unit and lifetime across the same algorithm. The TMA descriptor retains the full K.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Exposes operations shared by the three GEMM backends | — |
| `access.py` | Checks GEMM arguments, alias chains and write ranges and emits guarded loads and stores at boundaries | `validate_writeback`, `validate_product_views`, `guarded_load`, `guarded_store` |
| `padding.py` | Fixes copy shapes, checks capacity for trailing columns and padding and cropping grids and generates copy kernels | `RowCopyPlan`, `PaddingPlan`, `Padding`, `_copy_rows` |
| `sliced_k.py` | Allocates block-local scratch space and combines K partitions within a CTA | `scratch_type`, `reduce_slices` |
| `fp8.py` | Verifies FP8 tiling, shape and scaling for warp, single-CTA and paired-CTA implementations | `validate_fp8_tile` |
| `split_k.py` | Derives K per partition, validates workspace arguments, builds strided views and generates cross-partition reductions | `partition_problem`, `validate_partition_binding`, `validate_split_epilogue`, `partition_views`, `reduce_partitions`, `reduce_peeled` |

## `aic/core/codegen/nvgpu/matmul/mma_sync`

**Responsibility**  Translate warp partitioning, pipeline and rounding options into an mma.sync kernel.

**Ownership boundary**  All architectures supporting this mechanism reuse the same backend. Target selection remains in sched.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Exports lower and emit for warp-level mma.sync | — |
| `fp8.py` | Generates warp-level FP8 matrix multiplication kernel with tiling and reduction | `gen_fp8_gemm_mma` |
| `gemm.py` | Generates TF32 fragment, synchronous and multi-level pipelining, and batch writeback | `emit`, `_reduce_and_store_four_slices` |
| `lowering.py` | Converts warp counts to tiles and validates resolved geometry, rounding and load options | `lower`, `lower_tile`, `lower_geometry`, `_bind_geometry` |
| `plan.py` | Saves MMA shape, accumulator distribution, shared memory, and freeze options | `MmaPipeline`, `MmaSmemLayout`, `MmaOptions`, `MmaSyncPlan` |

## `aic/core/codegen/nvgpu/matmul/simt`

**Responsibility**  Parse per-thread tiling into register and shared memory layout, emit FP32 FMA.

**Ownership boundary**  Place thread blocks and SIMT pipelines here. Put paired instructions available only on specific SMs into the corresponding hardware directory.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Exports lower and emit for FP32 SIMT | — |
| `gemm.py` | Emits tiled loads, FMA, intra-block reductions, edge tiles and fused writeback | `emit` |
| `lowering.py` | Decodes per-thread MN and fixes prefetch, pipeline and optional paired FMA choices | `lower`, `lower_geometry` |
| `plan.py` | Checks thread subtiles, register ordering, shared memory strides and output grouping | `SimtPipeline`, `SimtSmemLayout`, `SimtPlan` |

## `aic/core/codegen/nvgpu/matmul/tcgen05`

**Responsibility**  Validate and generate a single CTA or persistent dual CTA Tensor Core matrix multiplication.

**Ownership boundary**  The entire generation process is bound to the TF32 descriptor here. Shared TMEM operations are placed on sm100.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Exports lower and emit for tcgen05 | — |
| `gemm.py` | Dispatches single-CTA and paired-CTA paths, checks writeback constraints and stages TF32 outputs | `emit`, `stage_tf32_output_chunk` |
| `lowering.py` | Checks TMA alignment, single-CTA pipelines, partitioning and persistent geometry | `lower` |
| `persistent.py` | Shares persistent CTA pairs, multicast, barriers and writeback between TF32 and FP8 | `emit_persistent_cta_pair_gemm`, `emit_persistent_tf32`, `_emit_pair` |
| `plan.py` | Stores TF32 schedules, physical storage, grids and waves | `SingleStorage`, `Tcgen05Plan` |
| `single_cta.py` | Statically unrolls single-CTA K groups, handling prefill, the final group, standalone 64-row output and fused writeback for full tiles | `emit_single_cta_tf32_gemm`, `_pipeline_groups` |
| `tensor_map.py` | Describes TF32 Tensor Map shapes and partitions and adjusts PTX parameters | `TensorMaps` |
| `fp8.py` | Generates a single CTA FP8 asynchronous copy pipeline | `gen_fp8_gemm_sm100` |
| `fp8_lowering.py` | Validates SM100 FP8 tiling, scaling, and storage constraints | `validate_fp8` |
| `storage.py` | Maintains single-CTA storage and the CTA-pair layouts and waves shared by FP8 and TF32 | `PairStorage`, `pair_storage`, `persistent_layout`, `single_storage` |

## `aic/core/codegen/nvgpu/reduction`

**Responsibility**  Bind the reduction problem to the scheduling in the physical plan, emit the kernel, and assemble the intra-graph parameters.

**Ownership boundary**  Handle only reduction-specific accesses, templates, and bindings. Cross-operator collective operations go to common. Scheduling goes to sched.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Exposes the reduction entry point | — |
| `access.py` | Decodes coordinates and handles slices, vector memory access and atomic accumulation | `address`, `atomic_sum`, `coordinates`, `indices`, `load_lanes`, `store_lanes` |
| `column.py` | Performs column reduction and partitioned writeback | `emit_column` |
| `compiler.py` | Selects the first valid plan and emits the kernel | `plan_reduction`, `emit_kernel` |
| `kernel.py` | Defines computation callbacks and kernel artifacts | `ReductionBody`, `NormalizationBody`, `ReductionKernel` |
| `lowering.py` | Checks resources and layouts and assigns threads and workgroups | `RowPlan`, `ColumnPlan`, `lower_reduction` |
| `poly.py` | Maps Poly statements, accesses and fusion to callbacks and assembles KernelSpec | `PolyBody`, `access_key`, `compile_reduction`, `bindings` |
| `row.py` | Implements row reductions and normalization | `emit_row` |
| `softmax.py` | Computes softmax in registers | `emit_softmax` |

## `aic/core/codegen/nvgpu/sm100`

**Responsibility**  Shared tensor memory, attention, and independent templates.

**Ownership boundary**  The general GEMM mechanism is assigned to matmul/. Specialized implementations for compute families and specific models are located in subdirectories.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Provides is_sm100 for architecture detection and collects specialized operations | `is_sm100` |
| `attention.py` | Shares attention tiling, dequantization and scoring across HCA and MLA | `AttnTile`, `dequant_fp8`, `smem_desc`, `score_mmas`, `byte_offset_fn` |
| `epilogue.py` | Checks whether adjacent accumulators can be paired and emits the FP32 epilogue | `PairEmitter`, `supports_pairs` |
| `f32x2_fma.py` | Provides paired row FMA operations for SIMT | `emit_f32x2_row_fma` |
| `postmix.py` | Binds shared memory and emits cross-head mixing and quantization | `gen_postmix_quant`, `emit_postmix`, `PostmixPlan`, `lower_postmix` |
| `split_topk.py` | Plans and emits split_topk routing | `gen_split_topk`, `emit_split_topk`, `SplitTopKPlan`, `lower_split_topk` |
| `tcgen05_gemm_ops.py` | Encapsulates descriptors, K grouping, TMEM lifetime, accumulator reads and output publication | `mma_f32_descriptor`, `tensor_map_addresses`, `prefetch_tensor_maps`, `mbarrier_ptr`, `init_gemm_barriers`, `tile_base` |

## `aic/core/codegen/nvgpu/sm100/communication`

**Responsibility**  TP4 release, counters, multicast, and collective communication.

**Ownership boundary**  Shared protocol does not depend on projections or HCA's private implementation.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Defines the package for TP4 publication, counters, multicast and collectives | — |
| `agpush.py` | Generates a BF16 cross-device push-based AllGather kernel | `GatherPlane`, `gen_agpush_kernel` |
| `bcast.py` | Generates a TopK index broadcast kernel | `gen_bcast_kernel` |
| `lowering.py` | Checks TP4 counters, slot capacity, vector ranges and the common grid | `MulticastLayout`, `PushPlan`, `lower_agpush`, `OneShotPlan`, `validate_oneshot`, `lower_oneshot` |
| `multicast.py` | Shares multicast send, receive and counter operations between OneShot and Down | `sanitize`, `increment_counter`, `receive_vector` |
| `oneshot_ar.py` | Emits multi-GPU AllReduce according to OneShotPlan | `emit_oneshot` |
| `push.py` | Implements vector mapping, phases and counter toggling for the push protocol | `PushPlane` |

## `aic/core/codegen/nvgpu/sm100/projection`

**Responsibility**  Cross-component projection physical plan, projection, and reduction emission.

**Ownership boundary**  Cross-GPU communication component for swapping and reusing, model combinations are passed in by the caller.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Defines the package for physical plans and emitters for shared projections and reductions | — |
| `down_ar.py` | Emits TP4 multicast reduction for Down projection | `reduce_down_row` |
| `gate_up.py` | Generates low-latency GateUp, Down and QUp projections from physical plans in projection/lowering | `emit_projection`, `gated_pair` |
| `lowering.py` | Binds projection phases, accumulation order, shared memory and the physical WK plan | `scale_pitch`, `smem_plan`, `ProjectionPlan`, `lower_projection`, `bind_projection`, `_bind_projection`, `WkPlan`, `lower_wk_proj` |
| `wk_proj.py` | Generates the split WK projection kernel for the Indexer | `gen_wk_kernel` |

## `aic/core/codegen/nvgpu/sm100/hca`

**Responsibility**  HCA input, attention tiling, merging, and WoA.

**Ownership boundary**  Reuse architecture-level attention tiling and communication protocols, launch binding for targets/nvgpu.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Defines the HCA input, attention partition, combine and WoA package | — |
| `c128.py` | Generates a C128 compression and cache update kernel | `gen_c128c_kernel`, `gen_c128w_kernel`, `gen_nrs_kernel`, `_helpers` |
| `cache.py` | Shares rotation and quantization encoding for raw and compressed HCA keys | `rotary_pair`, `quant_pair` |
| `combine.py` | Generates HCA partial reduction and multi-GPU push kernels | `late`, `combine_stage`, `gen_combine_kernel` |
| `core.py` | Generates kernels for HCA attention partitions and core computation | `qprep`, `partial_tile`, `gen_core_kernel`, `gen_partial_kernel`, `gen_late_tile` |
| `input_lowering.py` | Builds workspace and physical layouts for C128, KVGate and Q/KV preparation | `C128Plan`, `lower_c128`, `NormStorePlan`, `lower_norm_store`, `KvGatePlan`, `workspace_sizes`, `lower_kvgate`, `GateLayout` |
| `kvgate.py` | Generates KV gate projection and its shared memory accesses | `smem_kvgate_ms`, `gen_kvgate_ms_kernel`, `emit_gate` |
| `lowering.py` | Checks ordinary and late HCA partitions, persistent coverage, combine, QK and Postmix layouts | `CombinePlan`, `lower_combine`, `lower_partial`, `lower_core`, `lower_late_core`, `lower_standalone`, `lower_persistent`, `QkPlan` |
| `postmix.py` | Generates HCA postmix and quantization kernels | `postmix_stage`, `gen_postmix_kernel`, `_max_abs`, `_sf_offset`, `_quad_transpose` |
| `qk.py` | Generates the QK score computation kernel for HCA | `gen_qk_kernel` |
| `qkv_prep.py` | Generates the QKV preprocessing kernel for HCA | `q_role`, `k_role`, `gen_qkv_prep_kernel`, `qnorm_quant`, `_ops` |
| `qprep.py` | Generates single-token HCA query preparation kernels | `emit_qprep` |
| `ring.py` | Organizes the HCA warp-specialized ring pipeline | `Ring`, `_signed64` |
| `woa.py` | Generates the quantized WoA output projection kernel | `gen_woa_kernel` |
| `woa_lowering.py` | Checks WoA ring buffers, barriers, TMEM columns and tensor maps | `RingLayout`, `ring_layout`, `RingPlan`, `WoASlot`, `WoAPlan`, `lower_woa` |

## `aic/core/codegen/nvgpu/sm100/mla`

**Responsibility**  MLA cache, index, attention, projection, and decoding.

**Ownership boundary**  Shared tiling for HCA is grouped under attention.py, and cross-GPU protocols are in communication/.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Defines the MLA package for caching, indexing, attention, projections and decode | — |
| `bmm.py` | Generates MLA KC, VC and postmix projection kernels | `emit_bmm`, `bmm_tile`, `emit_postmix_gate`, `_rotate_query`, `_off` |
| `bmm_lowering.py` | Builds tiles, strides and shared memory layouts for KC, VC, postmix and multi-GPU gather | `MlaBmmPlan`, `_validate_bmm_tile`, `lower_kc`, `lower_vc`, `_plan`, `lower_postmix`, `lower_postmix_gate`, `lower_gathered_postmix`, `VcAgPlan` |
| `cache_lowering.py` | Checks row layouts and launch bounds for KVPrep, metadata and cache writes | `KvPrepPlan`, `lower_kvprep`, `MetaPlan`, `lower_meta`, `lower_expand`, `StorePlan`, `lower_store` |
| `combine.py` | Generates the local MLA partial reduction kernel | `gen_combine_local_kernel`, `combine_rows` |
| `core.py` | Generates MLA partitioned and persistent attention kernels | `partial_tile`, `gen_core_kernel`, `gen_split` |
| `core_lowering.py` | Checks MLA partitions, persistent work coverage and reduction geometry | `CorePlan`, `lower_partial`, `lower_core`, `CombinePlan`, `lower_combine` |
| `decode_lowering.py` | Builds physical plans for RoPE, RMS512, normalization and gated quantization | `Rope64Plan`, `lower_rope64`, `lower_query_rope`, `NormQuantPlan`, `lower_norm_quant`, `Rms512Plan`, `lower_rms512`, `GateQuantPlan` |
| `fusion.py` | Generates an MLA multi-stage fused kernel | `rmsnorm512_words`, `rotate_bf16x8`, `quantize_nope_word`, `emit_kvprep`, `emit_query_rope` |
| `indexer_k.py` | Generates MLA Indexer K kernels for pure two-output computation or paged storage | `gen_indexer_k_kernel` |
| `indexer_lowering.py` | Binds K/Q Indexer strides, grids and trailing rows | `IndexerKPlan`, `lower_indexer_k`, `IndexerQPlan`, `lower_indexer_q` |
| `indexer_q.py` | Generates MLA index Q rotation and quantization kernel | `gen_indexer_q_kernel` |
| `meta.py` | Generates MLA window and sequence-length expansion kernels | `address`, `emit_window`, `emit_expand` |
| `norm_quant.py` | Generates RMSNorm and grouped quantization kernel | `emit_norm_quant` |
| `paged_cluster.py` | Generates the paged TopK cluster kernel for partition selection | `gen_select_kernel` |
| `paged_topk.py` | Generates the paged TopK candidate filtering kernel | `results`, `Select`, `select_row`, `gen_topk_kernel` |
| `pmqa.py` | Generates paged MQA scoring and its tiled pipeline | `cta_tiles`, `pairs`, `head_sum`, `mma_tile`, `gen_pmqa_kernel` |
| `pmqa_lowering.py` | Binds paged MQA page maps, barriers, shared memory and grids | `PmqaPlan`, `lower_pmqa`, `map_layouts` |
| `rms512.py` | Generates a 512-dimensional RMSNorm kernel | `emit_rms512` |
| `rope.py` | Generates kernels for in-place rotation of MLA Q and K suffixes | `emit_rope64` |
| `sigmoid_gate_quant.py` | Generates Sigmoid gate operator and grouped quantization kernel | `e4m3_scale`, `scaled_e4m3`, `pack_e4m3_pairs`, `emit_gate_quant`, `gate_quant_vector` |
| `store.py` | Generates MLA kernels for KV quantization and paged writes | `emit_quant`, `emit_scatter`, `_row`, `_slot` |
| `topk_lowering.py` | Checks split constraints for paged TopK and generates cluster launch geometry | `cluster_storage`, `TopkCluster`, `PagedTopkPlan`, `lower_topk`, `lower_topk_split` |
| `vc_ag.py` | Generates VC projection and TP4 Gather kernel | `gen_vcag_kernel` |

## `aic/core/codegen/nvgpu/sm100/mhc`

**Responsibility**  mHC mixing, reduction, and head/tail processing.

**Ownership boundary**  Handle mHC computation and synchronization. Device occupancy and resource binding are confirmed by the caller.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Defines the package for mHC mixing, reduction and initial and final processing | — |
| `ar.py` | Fuses all-reduce with staged mHC computation and multi-GPU synchronization | `emit_mhc`, `f32_bits`, `post_mix`, `mix_partials`, `emit_step_2a` |
| `common.py` | Shares aligned loads and BF16 unpacking between HC Head and mHC Pre | `load_bf16_words`, `widen` |
| `head.py` | Generates the four-way HC Head mixing kernel | `HcHeadPlan`, `lower_hc_head`, `gen_hc_head`, `emit_hc_head` |
| `lowering.py` | Checks threads, shared memory and the 14/15-pointer ABI for HC Tail and mHC clusters | `HcTailPlan`, `lower_hc_tail`, `MhcPlan`, `lower_mhc` |
| `post.py` | Generates the mHC post-mix kernel | `MhcPostPlan`, `lower_mhc_post`, `gen_mhc_post`, `emit_mhc_post`, `_load_row` |
| `pre.py` | Generates the mHC pre-mix kernel | `MhcPrePlan`, `lower_mhc_pre`, `gen_mhc_pre`, `emit_mhc_pre` |
| `tail.py` | Fuses decoding tail operations including mixing, normalization, and auxiliary output | `gen_hc_tail_kernel`, `gen_hc_tail`, `_block_sum` |

## `aic/core/codegen/nvgpu/sm100/mlp`

**Responsibility**  MLP activation and quantization.

**Ownership boundary**  MLP private templates, cross-component projections are maintained by projection/.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Defines the MLP activation and quantization package | — |
| `situ_quant.py` | Generates SiTU activation and MXFP8 quantization kernel | `SituQuantPlan`, `lower_situ_quant`, `situ_activation`, `emit_situ_quant` |

## `aic/core/codegen/nvgpu/sm80`

**Responsibility**  Retain the original SM80 MLA decoding and tiling reduction implementation.

**Ownership boundary**  SM80 target is not available. Attention reusable kernel construction. Compilation target comes from AttentionPlan.

| File | Responsibility | Definitions |
|---|---|---|
| `mla.py` | Generates BF16 and FP16 split-KV main and combine kernels for the planned target | `MmaBuilder`, `load_q`, `KvTiles`, `online_softmax`, `p_fragments`, `scaled_rows`, `rescale`, `store_partials`, `main_kernel`, `combine_kernel`, `kernel_text` |

## `aic/core/codegen/nvgpu/templates`

**Responsibility**  Attach the whole-graph matching result to the attention, lookup table, quantization, or rotary position encoding implementation.

**Ownership boundary**  Consume the identified semantics. Reused matches are fused. Hardware selection and resource validation are checked separately by scheduling and lowering.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Exposes specialized whole-graph templates | — |
| `embedding.py` | Generates an index lookup table kernel | `gen_embedding`, `emit_embedding` |
| `group_quant.py` | Generates grouped FP8 quantization and UE8M0 scaling factors | `gen_group_quant`, `emit_group_quant` |
| `rope.py` | Generates GPT-J rotation with the required rounding points | `rotate_word`, `gen_rope`, `normalize_head` |

## Dialect audit tools

[Audit Entry](../../../../scripts/audit_dialects.py) outputs interface lists, detection results, and call reports as needed. [Independent Probe](../../../../scripts/probe_dialects.py) constructs examples, mutates inputs, and validates MLIR and LLVM. [Context Sample](../../../../scripts/dialect_fixtures.py) provides symbol tables, parent operations, blocks, and local values. Long-term regression maintenance is handled in [Dialect Test](../../../../tests/dialects/) and probes. Commands are described in [Usage Guide](../../../../scripts/audit_dialects.py).

## `aic/core/dialects`

**Responsibility**  Follow the [dialect construction contract](dialect.md) to write operands, declaration types, attributes, and Region in order into MLIR, returning a typed SSA result.

**Ownership boundary**  Dialect handles result derivation, parameter mapping, instruction ownership, and necessary native translation safeguards. Fixed signatures are directly emitted. Callers are responsible for type and semantic selection. Instruction validity is checked by MLIR or target validator. Hardware algorithms requiring multiple operations remain in codegen.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Aggregates MLIR dialect constructs into a module | — |
| `affine_map.py` | Constructs dimension, constant, and affine access mappings | `dim`, `constant`, `affine_map`, `identity_map` |
| `arith.py` | Defines integer and floating-point arithmetic, predicates, selection and casts | `OpName`, `ICmp`, `FCmp`, `FastMathFlags`, `binary_float_signature` |
| `bufferization.py` | Bridges tensors and buffers | `to_tensor`, `materialize_in_destination` |
| `builtin.py` | Defines built-in operations including modules and unrealized conversion casts | `on`, `dense_splat`, `module`, `unrealized_conversion_cast` |
| `compute.py` | Registers the native AIC dialect and constructs compute containers with yield | `register_dialect`, `compute` |
| `func.py` | Generates single-block functions with destination arguments and no return value | `func` |
| `gpu.py` | Defines GPU modules, functions, work-item coordinates and synchronization instructions | `ShuffleMode`, `on`, `thread_id`, `block_id`, `Dimension` |
| `linalg.py` | Defines structured computation, indexing maps and iteration regions | `index`, `iterator_types`, `generic`, `fill`, `yield_`, `matmul` |
| `llvm.py` | Handles low-level pointers, memory, aggregate types, and inline assembly operations | `FastMathFlags`, `SyncScope`, `AtomicOrdering`, `AtomicBinOp`, `alignment_attr` |
| `llvm_intrinsics.py` | Wraps instructions for LLVM intrinsics | `on`, `acos`, `asin`, `atan`, `cos` |
| `math.py` | Implements mathematical functions for MLIR | `on`, `absf`, `acos`, `acosh`, `asin` |
| `memref.py` | Defines memory references, views, indices, loads and stores | `on`, `alloc`, `alloca`, `alloca_scope`, `alloca_scope_return` |
| `nvgpu.py` | Defines specialized NVIDIA GPU dialect operations | `on`, `mbarrier_group_type`, `tensormap_descriptor_type`, `warpgroup_descriptor_type`, `warpgroup_accumulator_type` |
| `nvvm.py` | Defines NVVM target instructions, synchronization, Tensor Core operations and attribute syntax | `match_sync`, `kernel_attrs`, `on`, `addf`, `subf` |
| `nvvm_attrs.py` | Defines NVVM enumerations and attributes for code generation | `CTAGroup`, `FPRoundingMode`, `SaturationMode`, `MemScopeKind`, `ProxyKind` |
| `scf.py` | Defines structured loops, branches and region returns | `on`, `yield_`, `condition`, `reduce_return`, `reduce` |
| `tensor.py` | Constructs tensors and performs shape manipulations | `extract`, `empty`, `ranked_type`, `reshape`, `extract_slice` |
| `vector.py` | Defines vector construction, extraction and vector memory accesses | `on`, `vscale`, `step`, `broadcast`, `bitcast` |

## `aic/core/ir`

**Responsibility**  Provide a minimal shared implementation for building SSA, regions, and text syntax.

**Ownership boundary**  When reusing across dialects, scalar type and bitwidth judgment is handled in `core/dtypes.py`, shape, element type, and layout text parsing is in `core/ir/asm.py`, and dynamic SSA sequence count, region scope, and result binding are in `core/ir/builder.py`. Use declared types for fixed signatures and avoid dispatching by instruction name or re-validating type equivalence in shared layers.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Provides the entry point for constructing low-level IR | — |
| `asm.py` | Formats operations, block headers and types and parses nested shapes and element types | `index_list`, `string`, `functional_type`, `block_header`, `split_top_level`, `mask_type`, `matrix_shape`, `check_access`, `float_width` |
| `builder.py` | Manages monotonic SSA numbering, lexical scopes, regions and dialect bindings | `Value`, `OpBuilder`, `BoundDialect`, `check_operands`, `unpack_operands`, `operand_list`, `region_operands`, `typed_results`, `op_lines` |

## `aic/targets`

**Responsibility**  Organize compilation, execution, and resource binding by target device.

**Ownership boundary**  The entry handles FX rewriting and fallback. The target program consumes the imported results and strategies.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Organizes compilation, execution and resource binding by target device | — |

## `aic/targets/cpu`

**Responsibility**  Organize CPU baseline compilation and Poly scheduling, and hold the execution engine.

**Ownership boundary**  Poly uses the original MLIR when it rejects. Function construction is handled by core/codegen/cpu/.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Organizes CPU baseline compilation and Poly scheduling and owns the execution engine | — |
| `program.py` | Coordinates CPU Poly, baseline fallback and PyTorch input and output conversion | `compile_cpu`, `compile_kernel`, `poly_schedule` |
| `runtime.py` | Lowers to LLVM and manages the ExecutionEngine and NumPy argument descriptors | `CompiledKernel` |

## `aic/targets/nvgpu`

**Responsibility**  Choose Direct or Poly implementation from Linalg, organize GPU programs, load and launch them.

**Ownership boundary**  Two paths share the graph extraction and implementation registry. Launchers and resources are owned only by the target backend.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Selects Direct or Poly from Linalg and organizes GPU programs, loading and launches | — |
| `cuda.py` | Manages CUDA Driver module handles, function attributes, launch arguments, occupancy and Tensor Map encoding | `driver`, `LaunchConfig`, `_LaunchAttribute`, `load_module`, `unload_module`, `get_function`, `set_dynamic_smem`, `allow_nonportable_cluster`, `set_smem_carveout`, `max_active_clusters`, `launch_api`, `launch_arguments`, `encode_tensor_map` |
| `direct.py` | Selects registered implementations based on full coverage, trusted import, and request routing | `compile_direct` |
| `linalg.py` | Shares GPU preprocessing, extraction and logical grouping across Direct, Poly and module paths | `read_linalg`, `mlir_preprocess` |
| `poly.py` | Prepares the graph, selects a whole-graph implementation, maps statement groups and compiles and binds kernels according to alignment | `prepare_graph`, `bind_fp8`, `bind_attention`, `_whole_graph`, `build_gpu_module`, `map_stmt`, `map_group`, `compile_kernels`, `input_contracts`, `bind_kernel` |
| `program.py` | Manages graph inputs and outputs, guards, reuse of alignment variants, temporaries and launch order | `GpuProgram`, `bind_poly`, `_compile_poly` |
| `runtime.py` | Compiles modules to PTX, applies explicit patches, loads code and manages modules, launchers and the current stream | `compile_to_ptx`, `compile_module`, `kernels_ptx`, `load_kernels`, `PtxModule`, `Launcher` |

## `aic/targets/nvgpu/attention`

**Responsibility**  Compile partial and combine kernels and bind them to the device.

**Ownership boundary**  Fix the target and geometry according to AttentionPlan and retain the lifecycle of device cache and temporary space.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Compiles partial and combine kernels and binds them to the device | — |
| `program.py` | Connects matched attention graphs to plans and executable programs | `AttnProgram`, `compile_attention` |
| `runtime.py` | Binds partial and combine kernels per device, rejects cold binding during capture and allocates temporaries per call | `AttentionRuntime`, `allocate_workspace`, `_bind` |

## `aic/targets/nvgpu/matmul`

**Responsibility**  Select GEMM scheduling, measure candidates, and bind independent and intra-program schedules.

**Ownership boundary**  Instruction selection and emission are in core/codegen/nvgpu/matmul/. Timing and execution share the launch order.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Selects GEMM schedules, times candidates and binds standalone and in-graph programs | — |
| `direct.py` | Matches standalone contractions or complete writeback, checks inputs and fallback conditions and binds the GEMM path | `_compile_matmul`, `_matmul`, `_epilogue`, `admit_original_epilogue` |
| `dispatch.py` | Organizes candidates, explicit plans and tuning for standalone GEMM and in-graph contractions | `standalone_program`, `compile_contraction`, `_time_tiles` |
| `runtime.py` | Checks standalone emission signatures and compiles and binds multiplication, padding, cropping and reduction | `bind_program`, `bind_stages`, `bind_tensor_maps`, `_bind_padding` |
| `tune.py` | Manages candidate schedules, cache keys, and CUDA Graphs | `tune_matmul`, `tune_contraction`, `prefer_torch_mm`, `_device`, `_time_launch`, `_capture_launch` |

## `aic/targets/nvgpu/common`

**Responsibility**  Check the semantic origin of the full operator and its input/output contract, retain attention-compatible interfaces and mixed construction tools.

**Ownership boundary**  Existing calls are verified along the original interface. The new cross-operator emission tool first checks core/codegen/nvgpu/common.

| File | Responsibility | Definitions |
|---|---|---|
| `attn.py` | Adapts the dictionary-based attention entry point | `match_attention`, `schedule_for`, `AttnProgram` |
| `attention.py` | Validates the decode graph and binds inputs in original argument order | `match_attention`, `bind_attention` |
| `cache.py` | Extracts the input and output interface for MLA cache updates | `match_cache`, `cache_problem` |
| `memory.py` | Prepares dense aligned inputs for raw-pointer kernels and checks overlap between external outputs and other buffers | `dense_input`, `overlaps_any` |
| `collective.py` | Checks collective inputs, ordered results and mHC peer address ranges | `check_peer_addresses`, `check_push`, `check_oneshot`, `peer_ranges` |
| `tail.py` | Verifies the number, type, and device of the HC tail tensors before binding | `valid_tail_inputs` |
| `contracts.py` | Extracts standalone operator calling conventions and validates projections, reductions and partitions | `contract`, `arguments`, `match_projection`, `match_combine`, `verify_partial` |
| `hca_core.py` | Validates data flow and state changes across the entire HCA computation | `match_core` |
| `hca_partial.py` | Checks users, writes and ordered destinations of partitioned statements | `match_partial` |
| `hca_postmix.py` | Checks both postmix output layouts and their consumers | `match_postmix` |
| `hca_qk.py` | Checks the complete QK call and additional users before canonicalization | `match_qk` |
| `operators.py` | Verifies complete operator contracts for quantization, rotation, routing, mixing, contraction and lookup | `match_group_quant`, `match_rope`, `match_split_topk`, `match_mhc_post`, `match_hc_head`, `match_fp8_gemm`, `match_embedding` |
| `softmax.py` | Validates row reduction of Softmax using the import formula and binds the fused path | `proven_row`, `fuse_softmax` |
| `woa.py` | Checks grouped contractions, scale indexing and output uniqueness | `match_woa` |

## `aic/targets/nvgpu/sm100`

**Responsibility**  Bind SM100 specific implementation, runtime resources, and call arguments.

**Ownership boundary**  Distinguish same-named files by actual import. The generic GEMM tcgen05 backend is located at core/codegen/nvgpu/matmul.

| File | Responsibility | Definitions |
|---|---|---|
| `hc_tail.py` | Binds HC Tail and mHC Tail separately, sharing the emitter while preserving each calling convention | `bind_tail`, `_import_problem`, `HcTail`, `compile_mhc_tail` |
| `fp8_runtime.py` | Performs parameter validation and output allocation shared by three FP8 implementations | `fp8_operands` |
| `fp8_mma.py` | Binds small shape GEMM with FP8 using mma.sync | `Fp8MmaGemm` |
| `mhc.py` | Binds the multi-GPU mHC cluster kernel and compiles PTX for standalone tests | `bind_mhc`, `gen_step_2a`, `gen_step_2b` |
| `tc100.py` | Binds SM100 FP8 matrix multiplication schedules and runtime programs | `Tc100Gemm`, `Fp8GemmProgram`, `bind_fp8_gemm` |
| `tc100_tma.py` | Builds tensor maps and packs scales for persistent FP8 matrix multiplication with CTA pairs | `encode_tensormaps`, `pack_scales`, `Tc100Gemm2` |
| `down.py` | Binds local projection with optional communication address and encodes tensor mapping | `bind_projection`, `bind_down`, `bind_mla_projection`, `bind_local_projection`, `encode_tensormaps` |
| `mla_combine.py` | Binds local MLA tiling reduction | `bind_local_combine` |
| `mla_core.py` | Binds partitioned attention and a persistent work queue | `bind_partial`, `bind_core` |
| `oneshot.py` | Binds multi-GPU sum resources without advancing counters before execution | `OneShotKernel`, `bind_oneshot` |
| `paged_topk.py` | Binds paged filtering and allocates cluster workspaces per stream | `resident`, `bind_paged_topk` |
| `pmqa.py` | Binds validated paged MQA scoring and tensor maps | `bind_pmqa`, `_maps` |
| `situ_quant.py` | Binds activation with explicit rounding and grouped quantization | `bind_situ` |
| `wk_proj.py` | Binds BF16 Indexer key projection | `bind_wk_proj` |

## `aic/targets/nvgpu/sm100/hca`

**Responsibility**  Bind the full HCA semantics to partial computation, reduction, postmix and projection implementations.

**Ownership boundary**  Select the implementation along the original call site. Module-level control and cross-step state are managed by module/.

| File | Responsibility | Definitions |
|---|---|---|
| `combine_binding.py` | Binds validated local reduction and ordered push | `bind_combine` |
| `core_binding.py` | Binds TP4 exchange resources and grid counters | `bind_core` |
| `partial_binding.py` | Binds full partitions or deferred updates | `bind_partial` |
| `postmix_binding.py` | Binds inverse rotation, contraction and block quantization together | `bind_postmix` |
| `qk.py` | Binds the single-CTA query scoring implementation that uses tensor memory | `bind_qk` |
| `woa_binding.py` | Binds WoA pointers and TMA descriptors passed by value | `bind_woa` |
| `input.py` | Builds launchers for HCA query, gating and compressor preparation | `query`, `gate`, `prepare`, `compression` |

## `aic/targets/nvgpu/sm100/mla`

**Responsibility**  Bind MLA projection, rotation, cache writeback, and cross-GPU transfer.

**Ownership boundary**  Verify page tables, addresses, and parameter layout. Layer identification, weights, and stream dependencies belong to module/mla.

| File | Responsibility | Definitions |
|---|---|---|
| `indexer.py` | Matches complete Indexer K/Q semantics and ABI, consults offline policy and binds pure computation or paged writes | `indexer_workload`, `_select_warps`, `_indexer_abi`, `_aligned_input`, `_indexer_binary`, `compile_indexer_k`, `compile_indexer_q` |
| `metadata_binding.py` | Binds window metadata kernels and reuses device code across launch grids | `bind_metadata` |
| `projection.py` | Binds complete KC, VC, and post-mix projections before graph capture | `bind_vc`, `bind_kc`, `bind_kc_rope`, `bind_postmix` |
| `push.py` | Binds the TP4 push protocol for index broadcast and head gather | `broadcast_indices`, `gather_heads` |
| `stages.py` | Prepares cache binding, rotates, and writes data | `bind_standalone`, `bind_store`, `bind_both`, `bind_rotation` |
| `store_binding.py` | Binds quantization, packed cache writes and scatter stores | `bind_store`, `bind_quant`, `bind_scatter` |
| `vc_binding.py` | Combines local VC projection with ordered TP4 gather | `bind_vc_ag` |
| `decode.py` | Binds normalization, gating and rotation under the MLA calling convention and limits in-place writes | `_launch`, `_norm`, `_gate`, `_rope`, `_postmix_gate` |

## `aic/fusion`

**Responsibility**  Identify FX or extracted statement structure, verify operands, consumers, and fusion conditions.

**Ownership boundary**  Single operator can also match here. Rewrite FX in backend.py and importer/reinplace.py. Template writeback to check epilogue.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Exports the region rule decorator and priorities | — |
| `attention.py` | Identifies the MLA decode topology composed of complete FX operators | `decode`, `AttentionContext`, `match_attention` |
| `embedding.py` | Fuses lookup and replication when the candidate contains every consumer | `fuse_embedding_expand` |
| `iteration.py` | Calls FusionContext.collect to partition closed chains | `contraction`, `reduction`, `elementwise` |
| `generic.py` | Preserves legacy imports for `core/statement_lowering.py` | — |
| `common.py` | Analyzes region SSA values, external users and iteration classes | `FusionContext`, `captures`, `module_layouts`, `equivalent_module`, `equivalent_source`, `equivalent_chain`, `_isolated`, `_walk` |
| `driver.py` | Selects logical candidates by priority, preserving operator hierarchy and merging compute regions only in dump copies | `fuse_regions`, `group_operators`, `dump_selection` |
| `registry.py` | Indexes decorator-registered rules by semantics or iteration class | `Priority`, `Pattern`, `Registry` |
| `matmul.py` | Preserves legacy imports for `core/contraction.py` | — |
| `nvgpu.py` | Matches initialization, main computation, writeback and normalization and constructs a FusionGroup | `FusionGroup`, `match_group`, `_zero_fill_before` |
| `reduce.py` | Recognizes row and column reductions | `match_rowreduce`, `match_colreduce` |
| `axis.py` | Analyzes logical tensor axis relationships from imported computation categories | `AxisRelation`, `relation` |

## `aic/fusion/special`

**Responsibility**  Define the dedicated P0 rules and their applicable conditions.

**Ownership boundary**  Read-only return candidates, public Driver is responsible for merging.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Loads built-in rules | — |
| `fp8.py` | Recognizes closed calls for weight transposition and scaled matrix multiplication | `scaled_mm_call`, `match_scaled_mm` |
| `hc_tail.py` | Recognizes the full mHC Post, Head and RMSNorm chain and its suffix | `tail` |
| `indexer_k.py` | Recognizes K/Q preparation chains and distinguishes rounding, rotation range and weight shape | `match_indexer_k`, `match_indexer_q`, `_matches`, `_operands` |
| `hca_input.py` | Recognizes HCA gating and query calls through the final store | `gate`, `query` |
| `mla.py` | Checks input order and output storage for MLA normalization, gating, rotation and postmix | `qnorm`, `knorm`, `gatequant`, `rope`, `mix_outputs`, `postmix_gate` |

## `aic/integration`

**Responsibility**  Provide the call scope required for framework adaptation.

**Ownership boundary**  The model orchestration is grouped into Module. Test plugins and check against the reference are maintained under tests.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Defines the framework integration package | — |
| `scoped.py` | Overrides functions in the current call context and restores them on exit | `original`, `override` |

## `aic/integration/sglang`

**Responsibility**  Register SGLang model calls and adapt model methods in a single forward pass.

**Ownership boundary**  The framework holds the original call and schema. Only the runtime interface is connected here. Test hooks are installed externally.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Defines the SGLang integration package | — |
| `bindings.py` | Lazily resolves model entry points for registered framework calls | `_mlp`, `_attention`, `_mhc` |
| `c128_adapter.py` | Integrates compression and normalized stores within a limited scope | `c128_scope` |
| `mla.py` | Scopes Indexer and cache adapters to one forward pass and validates direct-write addresses | `ForwardState`, `direct_kv_store`, `patched` |

### External test entry points

- The caller for independent testing and fake is located in `tests/ops/framework/`. The compiler does not load the test package or create a Torch schema during import.
- `tests/modules/mla/shadow.py` provides snapshots and per-item comparisons. The caller injects observation functions as needed.

## `aic/importer`

**Responsibility**  Convert registered FX overloads or internal functions into Linalg with explicit types, shapes, and access relations.

**Ownership boundary**  The root directory organizes shared formulas by common operator categories. Model computations are placed in corresponding subdirectories using the unified FX registration entry and replay logic. See [Importer directory ownership](../SKILL.md#importer-ownership).

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Imports categories in dependency order to trigger registration | — |
| `attention.py` | Propagates closed attention subgraph attributes and shares contraction, partial reduction and output entry points between HCA and MLA | `attention_options`, `decode_signature`, `contract`, `merge_partials`, `import_combine` |
| `binary.py` | Lowers binary arithmetic with separate handling for tensor and scalar right operands | `binary`, `add`, `mul`, `div` |
| `collective.py` | Defines numerical semantics for broadcasting, concatenation and ordered summation | `import_push`, `import_oneshot` |
| `common.py` | Manages SSA, types, FX parameters, row-wise layout, and result packing | `ImporterEmitter`, `Rows`, `fx_arg`, `tensor_arg`, `bf16_matrix` |
| `compute.py` | Constructs Linalg broadcasts, reductions and means with dialect operations | `pointwise`, `reduction`, `reduce_mean` |
| `driver.py` | Resolves FX inputs by signature, checks devices, types and ordered outputs and records the original call | `ImportTrace`, `import_fx` |
| `fp8.py` | Converts single-scale matrix multiplication and block scaling computation into Linalg | `fp8_gemm` |
| `gather.py` | Maps embedding lookups to indexed accesses | `embedding` |
| `matmul.py` | Imports mm, bmm, and addmm to construct multiply-add operations and initialize the model | `matmul`, `addmm` |
| `norm.py` | Imports LayerNorm, RMSNorm and the shared reciprocal RMS computation | `rms_norm`, `layer_norm_fp32`, `inv_rms`, `emit_inv_rms` |
| `projection.py` | Validates projection roles and shares grouped dot products, scale decoding and final rounding | `import_projection`, `projection` |
| `quant.py` | Expresses row, group, MX and Postmix quantization and checks scale formats | `quantize_mx`, `postmix_quant`, `rowwise_fp8_quant`, `weighted_rowwise_fp8_quant`, `weighted_quant` |
| `reduce.py` | Validates ATen parameters and orchestrates reduction and Softmax operations | `softmax` |
| `registry.py` | Unifies FX target registration, import capability checks and standalone model bindings and rejects duplicate registrations | `OpSpec`, `lookup`, `lowering`, `module_bindings`, `lower` |
| `reinplace.py` | Removes redundant clones and copybacks when safe in the candidate graph and preserves the original FX graph | `reinplace` |
| `replay.py` | Reconstructs a reference from registered computations to validate external IR | `call_kind`, `call_source`, `indexer_source`, `attention_source`, `embedding_source` |
| `rope.py` | Imports NeoX and existing rotary templates | `emit_rope`, `rope_neox`, `emit_rope_neox` |
| `select.py` | Computes expert ranks in stable order, weights and optional normalization | `emit_split_topk`, `routing` |
| `transform.py` | Imports normalization Hadamard transform | `hadamard128`, `hadamard`, `emit_hadamard` |
| `unary.py` | Lowers activations, unary math and type conversions | `unary`, `activation`, `gelu`, `tanh`, `cast` |
| `view.py` | Handles views and layouts for transpose, slice, split and related operations | `permute`, `transpose`, `alias_view`, `slice_view`, `slice_tensor` |

## `aic/importer/hca`

**Responsibility**  Define computations for HCA compression, caching, partitioned attention and projections.

**Ownership boundary**  Preserve the order of cache writes, state updates, and outputs. Reuse the attention formula from the parent directory.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Declares a component subpackage whose registrations load through the root package | — |
| `cache.py` | Expresses HCA compression, normalization, cache addressing and writes | `compression`, `write_rows`, `cache_rows`, `import_rows` |
| `core.py` | Combines attention, reduction and Postmix while retaining synchronization state outputs | `import_core` |
| `input.py` | Expresses input promotion, mixed-precision dot products and query rotation | `promote`, `dot`, `qrotate`, `emit_qrotate`, `graph` |
| `partial.py` | Expresses partitioned attention, publication masks and observable state updates | `import_partial` |
| `postmix.py` | Expresses inverse rotation, head mixing, BF16 rounding and packing by plane | `import_postmix` |
| `qk.py` | Expresses FP32 accumulation for KV and transposed queries | `import_qk` |
| `woa.py` | Expresses physical scale layout, grouped contraction and rounding for WoA | `import_woa`, `grouped_projection` |

## `aic/importer/mhc`

**Responsibility**  Define mHC reduction epilogue, stream mixing, and tail normalization.

**Ownership boundary**  Express independent rounding positions and visible outputs. Communication scheduling belongs to the target layer.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Declares a component subpackage whose registrations load through the root package | — |
| `allreduce.py` | Computes local mHC and ordered quantization outputs from reduced inputs | `import_mhc_ar` |
| `compute.py` | Provides scalar computation shared between mHC import and emit | `mix_streams`, `sigmoid`, `head_gate`, `weighted_sum`, `scale_exponent`, `mx_exponent` |
| `mix.py` | Expresses mHC Post, Pre, Sinkhorn and Head computation and rounding | `emit_mhc_post`, `emit_mhc_pre`, `emit_mhc_head` |
| `tail.py` | Defines HALOps Post rounding, epsilon outside the square root, final normalization and optional mean | `import_tail` |

## `aic/importer/mla`

**Responsibility**  Define MLA indexing, paged access, partitioned contractions and projection computations.

**Ownership boundary**  Describe the logical semantics of paged read and write. The caller maintains the resources and launch order.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Declares a component subpackage whose registrations load through the root package | — |
| `bmm.py` | Expresses access patterns for batched projections and head mixing | `import_projection`, `import_postmix` |
| `cache.py` | Expresses cache windows, rotation, quantization and scatter writes by role | `integer`, `idx`, `i32`, `expand`, `import_cache` |
| `decode.py` | Combines MLA Indexer, gating, normalization and rotation formulas | `prepare_graph`, `prepare_q_graph`, `graph`, `emit_mix`, `emit_rotate` |
| `paged_topk.py` | Expresses paged index candidate filtering and result updates | `import_paged_topk` |
| `partial.py` | Expresses partial and full MLA attention | `import_mla_partial` |
| `pmqa.py` | Reads paged keys and scales, computes scores and preserves padding | `PagedCall`, `import_pmqa` |

## `aic/importer/mlp`

**Responsibility**  Define MLP-specific activation and quantization combinations.

**Ownership boundary**  The general quantization formula is reused from the parent directory. Input binding and shape eligibility are checked by the backend.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Declares a component subpackage whose registrations load through the root package | — |
| `situ_quant.py` | Expresses gated activation, rounding, and MX quantization | `import_situ` |

## `aic/module`

**Responsibility**  Bind dedicated kernels, organize weights, states, caches, and communication.

**Ownership boundary**  Distinguish registration, single-kernel packaging, and multi-step composition by the caller. New instructions are passed to the generator. Hardware selection is handled by the scheduler.

| File | Responsibility | Definitions |
|---|---|---|
| `projection.py` | Shares projection binding, validation, descriptor caching and execution | `_Projection` |
| `runtime.py` | Distinguishes cold misses during graph capture from runtime failures | `ColdCapture` |

## `aic/module/communication`

**Responsibility**  Maintain cross-component collective communication programs and workspace.

**Ownership boundary**  Manage communication resource lifecycle and call order. Device tiling is owned by the scheduler.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Defines the shared communication package | — |
| `agpush.py` | Caches BF16 AllGather bindings by workspace geometry and policy | `AllGatherPush`, `_binding_key` |
| `combine.py` | Binds and runs HCA partial reduction and multi-GPU push | `CombineWorkspace`, `CombinePush` |
| `multicast.py` | Manages cross-device multicast workspace | `MulticastWorkspace` |
| `oneshot_ar.py` | Binds the AllReduce kernel and manages the communication workspace | `Workspace`, `OneShotAr`, `_byte_range`, `_overlap` |
| `push_vote.py` | Runs a same-host TP4 vote before execution | `HostVote`, `group_vote` |

## `aic/module/hca`

**Responsibility**  Manage HCA compression, input, attention, tail calls, and state.

**Ownership boundary**  After pre-check, decide whether to take over the original call, and independently check against the reference for testing.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Exports HCA binding and dispatch functions | — |
| `c128.py` | Binds and invokes C128 compression and cache update | `UnsupportedBuffer`, `C128`, `NormRopeStore`, `_check_buffer` |
| `hca_core.py` | Binds and runs HCA attention partitions and core computation | `Core` |
| `hca_input.py` | Imports and binds HCA input computation | `bind`, `bind_rows` |
| `hca_partial.py` | Binds and runs local HCA partial computation | `Partial` |
| `hca_postmix.py` | Binds and runs HCA postmix and quantization | `PostmixQuant` |
| `hca_qk.py` | Binds and invokes the QK score computation in HCA | `QkScores` |
| `hca_split.py` | Checks both HCA streams before running partitioned work | `HcaSplit` |
| `hca_tail.py` | Handles attention replacement, HCA projection binding and fallback | `query_projection`, `project_query`, `HcaTailBinding`, `set_hca_module_resolver`, `aic_module_attention` |
| `kvgate.py` | Binds and invokes the KV gate projection operator | `KvGate`, `_overlap` |
| `projection.py` | Defines HCA query and gate projections | `QUp`, `Gate`, `WoB` |
| `qkv_prep.py` | Binds and invokes HCA's QKV preprocessing | `QkvPrep` |
| `qnorm.py` | Binds query normalization, dimension expansion, and K-cache write operations | `QNormUp` |
| `qprep.py` | Binds and runs single-token HCA query preparation | `QPrep` |
| `split_core.py` | Coordinates experimental TP4 partition execution and layer binding | `SplitCore`, `SplitLayer` |
| `woa.py` | Binds the WoA projection and composes separate Gate and WoB calls | `WoA`, `WoAGate` |

## `aic/module/mhc`

**Responsibility**  Organize mHC communication fusion and decoding tail compilation.

**Ownership boundary**  Hold the model layer parsing and workspace dependencies, with numerical references left in tests/ops.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Exports the model entry points | — |
| `hc_tail.py` | Compiles the fused decode tail kernel | `compile_tail` |
| `mhc.py` | Checks mHC communication fusion coverage and chooses the original path or a launcher | `aic_fused_all_reduce_mhc`, `_original`, `_warn`, `_covered`, `set_mhc_workspace_resolver` |

## `aic/module/mla`

**Responsibility**  Manage MLA index, caching, attention, projection, and cross-stream dependencies.

**Ownership boundary**  The production path executes once. Check against the reference and reference index replacement are managed by the test plugin.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Exports the model entry points | — |
| `bcast.py` | Binds and invokes TopK index broadcasting | `TopkBroadcast` |
| `indexer_k.py` | Calls the pure computation graph, validates paged cache addresses and binds and executes one write | `IndexerKStore` |
| `indexer_q.py` | Composes and binds MLA Indexer Q rotation and quantization | `IndexerQ` |
| `kvprep.py` | Binds and runs preparation of new MLA KV entries | `MlaKvPrep` |
| `mla.py` | Identifies MLA layers and organizes attention plans and forward execution | `aic_mla_attention`, `is_mla`, `_plans_for`, `resolve_mla` |
| `mla_bmm.py` | Binds and invokes MLA's KC, VC, and post-mix projection kernels | `BmmKc`, `BmmVc`, `PostmixBmm`, `_Projection` |
| `mla_combine.py` | Binds and runs the local MLA partial reduction | `CombineLocal` |
| `mla_core.py` | Binds and runs MLA attention partitions and persistent computation | `MlaPartial`, `MlaCore`, `_validate`, `_problem`, `_bind` |
| `mla_decode.py` | Checks decode bindings and warmup before capture | `bind`, `try_bind` |
| `mla_fusion.py` | Binds and runs multi-stage MLA fusion | `FusionStages` |
| `mla_meta.py` | Binds and runs MLA window and sequence-length expansion and evicts least recently used launchers | `check`, `WindowRows`, `SeqlensExpand`, `_LaunchEntry`, `_Metadata` |
| `mla_ops.py` | Coordinates MLA stage calls, cross-stream dependencies and adapter scope | `forward_selected`, `_prepare_indexer_q`, `_contig`, `_kernel`, `_note` |
| `mla_rope.py` | Binds and runs in-place rotation of MLA Q and K suffixes | `Rope64`, `_span` |
| `mla_workspace.py` | Manages Push workspaces by stream, communication group and configuration | `push_workspace` |
| `norm_quant.py` | Binds and invokes RMSNorm with grouped quantization | `norm_layout`, `RmsNormQuant` |
| `paged_topk.py` | Builds and binds paged TopK and split variants and verifies workspace device and stream before launch | `build`, `TopkPaged`, `TopkSplit` |
| `pmqa.py` | Binds and runs paged MQA Indexer scoring | `PagedMqaLogits` |
| `projection.py` | Combines projection and tail operations for MLA | `MlaProjection`, `MlaProjectionAdapter`, `MlaGate`, `MlaQkvA`, `MlaTail` |
| `rms512.py` | Binds and calls 512-dimensional RMSNorm operator | `Rmsnorm512` |
| `sigmoid_gate_quant.py` | Binds and invokes Sigmoid gate with grouped quantization | `SigmoidGateQuant` |
| `store_mla.py` | Checks MLA KV quantization and paged write arguments, then binds and launches within one call | `KQuantSeparate`, `SetMlaKvBuffer`, `StoreMla`, `_Store`, `_check`, `_signature` |
| `vc_ag.py` | Binds and invokes VC projection and TP4 gather operator | `VcAg` |
| `wk_proj.py` | Binds and runs split WK projection for the Indexer | `WkProj` |

## `aic/module/mlp`

**Responsibility**  Organize MLP projection, activation, and reduction for single GPU and TP4.

**Ownership boundary**  Responsible for multi-stage dependencies and fallback before launch. Shared communication resources belong to communication.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Exports the model entry points | — |
| `dense_mlp.py` | Composes dense MLP and TP4 stages | `DenseMLP`, `DenseMLPTP4` |
| `mlp.py` | Resolves the layer on each call and checks single-GPU or TP4 eligibility before execution or fallback | `aic_module_mlp`, `set_mlp_module_resolver`, `decode_mlp`, `_resolve_layer`, `_bindings` |
| `projection.py` | Describes MLP up projection, down projection and TP4 reduction | `GateUp`, `Down`, `DownWorkspace`, `DownAllReduce` |
| `situ_quant.py` | Binds and invokes SiTU activation with MXFP8 quantization | `SituQuant` |

## `aic/problems`

**Responsibility**  Shared computation dimensions, precision, and external layout across stages.

**Ownership boundary**  Follow [Problem ownership](../SKILL.md#problem-ownership). Scheduling, Lowering and binding handle target eligibility and physical resources.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Collects problem descriptions independent of schedules and targets | — |
| `attention.py` | Defines decode shapes, argument order and finite scale constraints | `AttentionProblem` |
| `elementwise.py` | Describes elementwise iteration domains and types | `ElementwiseProblem` |
| `embedding.py` | Defines lookup and replication dimensions | `EmbeddingProblem` |
| `group_quant.py` | Encodes FP8 values and packs scales | `scale_strides`, `GroupQuantProblem` |
| `matmul.py` | Stores M/N/K, four data types and caller buffer shapes in MatmulProblem | `MatmulProblem` |
| `postmix.py` | Defines cross-head mixing and group quantization semantics | `PostmixProblem` |
| `projection.py` | Defines shared gated input and output projection contracts | `GateProjection`, `OutputProjection`, `validate_gated_inputs` |
| `reduction.py` | Saves reduction axes, shape, operations, type, and normalization semantics | `ReductionOp`, `ReductionProblem` |
| `rope.py` | Specifies rotation direction and optional normalization semantics | `RopeProblem` |
| `split_topk.py` | Implements routing semantics for two feature paths | `SplitTopKProblem` |

## `aic/problems/communication`

**Responsibility**  Communication volume, payload, and reduction dimension.

**Ownership boundary**  Follow [Problem ownership](../SKILL.md#problem-ownership). Scheduling, Lowering and binding handle target eligibility and physical resources.

| File | Responsibility | Definitions |
|---|---|---|
| `agpush.py` | Defines the logical element count and type per rank | `PushProblem` |
| `oneshot_ar.py` | Performs vector reduction across multiple devices | `OneShotProblem` |

## `aic/problems/hca`

**Responsibility**  HCA page, projection, and tiling results.

**Ownership boundary**  Follow [Problem ownership](../SKILL.md#problem-ownership). Scheduling, Lowering and binding handle target eligibility and physical resources.

| File | Responsibility | Definitions |
|---|---|---|
| `c128.py` | Defines C128 shape and layout constraints | `C128Problem`, `NormStoreProblem` |
| `combine.py` | Describes HCA partial reduction and multi-GPU push inputs, outputs and shape constraints | `HcaCombineProblem` |
| `core.py` | Describes the inputs, outputs and shape constraints of HCA attention partitions and core computation | `CoreProblem` |
| `kvgate.py` | Defines KvGate shape and layout constraints | `KvGateProblem` |
| `postmix.py` | Defines HCA postmix layouts | `HcaPostmixProblem` |
| `projection.py` | Describes HCA query expansion, gating and output projections | `QUpProblem`, `GateProblem`, `WoBProblem` |
| `qk.py` | Identifies the logical dimensions for the hca_qk operator | `QkProblem` |
| `qkv_prep.py` | Defines logical shapes and input constraints for QkvPrep | `QkvPrepProblem`, `page_bytes` |
| `qprep.py` | Normalizes and rotates the HCA query | `QPrepProblem` |
| `woa.py` | Defines logical shapes and input constraints for WoA | `WoAProblem` |

## `aic/problems/mhc`

**Responsibility**  mHC hybridization, normalization, and cross-GPU semantics.

**Ownership boundary**  Follow [Problem ownership](../SKILL.md#problem-ownership). Scheduling, Lowering and binding handle target eligibility and physical resources.

| File | Responsibility | Definitions |
|---|---|---|
| `ar.py` | Models mHC residual updates and optional multi-GPU summation | `MhcProblem` |
| `head.py` | Configures four-way mixing and precision parameters | `HcHeadProblem` |
| `post.py` | Defines residual mixing dimensions | `MhcPostProblem` |
| `pre.py` | Configures four-way mixing and precision parameters | `MhcPreProblem` |
| `tail.py` | Defines decode tail shapes and precision | `HcTailProblem`, `tail_inputs` |

## `aic/problems/mla`

**Responsibility**  MLA projection, caching, rotation, and paged attention.

**Ownership boundary**  Follow [Problem ownership](../SKILL.md#problem-ownership). Scheduling, Lowering and binding handle target eligibility and physical resources.

| File | Responsibility | Definitions |
|---|---|---|
| `bmm.py` | Defines batched matrix multiplication for MLA | `MlaBmmProblem` |
| `combine.py` | Defines local MLA combine | `MlaCombineProblem` |
| `core.py` | Defines logical dimensions and scaling for MLA sparse attention | `MlaCoreProblem` |
| `indexer_k.py` | Defines logical shapes and input constraints for IndexerK | `IndexerKProblem` |
| `indexer_q.py` | Defines logical shapes and input constraints for IndexerQ | `IndexerQProblem` |
| `kvprep.py` | Defines fused MLA cache preparation | `KvPrepProblem` |
| `meta.py` | Specifies the number of rows, length, and page size for MLA window metadata | `MetaProblem` |
| `norm_quant.py` | Defines MLA normalization and group quantization | `NormQuantProblem` |
| `pmqa.py` | Defines logical shapes and input constraints for Pmqa | `PmqaProblem` |
| `projection.py` | Defines MLA projection roles, fixed geometry and tail projections | `MlaProjectionProblem`, `TailGateProblem`, `TailOutputProblem` |
| `rms512.py` | Defines MLA normalization over 512 columns | `Rms512Problem` |
| `rope.py` | Defines interleaved MLA rotation | `Rope64Problem` |
| `sigmoid_gate_quant.py` | Defines GateQuant shape and layout constraints | `GateQuantProblem` |
| `store.py` | Encodes and writes MLA cache data | `StoreProblem` |
| `topk.py` | Defines logical shapes and input constraints for PagedTopk | `PagedTopkProblem` |
| `wk_proj.py` | Enforces shape and layout constraints on the Wk tensor | `WkProblem` |

## `aic/problems/mlp`

**Responsibility**  MLP Projection and Quantization Semantics.

**Ownership boundary**  Follow [Problem ownership](../SKILL.md#problem-ownership). Scheduling, Lowering and binding handle target eligibility and physical resources.

| File | Responsibility | Definitions |
|---|---|---|
| `projection.py` | Describes MLP up projection and local or multi-GPU down projection with explicit communication group size | `GateUpProblem`, `DownProblem`, `DownAllReduceProblem` |
| `situ_quant.py` | Describes SiTU activation and MXFP8 quantization inputs, outputs and shape constraints | `SituQuantProblem` |

## `aic/sched`

**Responsibility**  Compute ISL dependencies and scheduling. Explain scheduling IR, patterns, and user overrides. Dispatch scheduling by target.

**Ownership boundary**  Options for cross-targets are placed at this layer with IR semantics. Device-specific rules are in the target subdirectory.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Exports the scheduling IR Program and SchemaError | — |
| `attention.py` | Reads explicit attention overrides and checks instruction families and operation fields | `schedule_for`, `plan_of` |
| `ir.py` | Defines schedule operations, attribute schema, text encoding/decoding, and program factory | `SchemaError`, `Program`, `check_schema`, `matmul_tc`, `matmul_fma` |
| `isl_select.py` | Selects FP32 candidate based on iteration domain and memory access analysis | `analyze`, `_Op`, `_MatmulStmt`, `select_f32` |
| `lower.py` | Reads the Matmul program at each compilation, checks precision permissions, tiling and A/B pipelines, then decodes candidates | `active_plan`, `Plan` |
| `select.py` | Stores call constraints in MatmulOptions and dispatches search and selection by target.backend | `MatmulOptions`, `_scheduler`, `matmul_schedules`, `select_matmul`, `matmul_candidates` |
| `state.py` | Checks required operations, unique qualified keys, numeric domains and enforceable explicit constraints per instruction family | `checked_ops` |
| `strategy.py` | Separates compilation dispatch from tiling mode and handles conflicting overrides | `CompileMode`, `TilingMode`, `compile_mode`, `tiling_mode`, `vectorization_enabled`, `manual_override` |
| `poly.py` | Analyzes ISL dependencies and parallel legality to generate schedule and tiling | `compute_deps`, `build_schedule`, `check_parallel`, `_relations` |

## `aic/sched/matmul`

**Responsibility**  Combine the problem, logical axes, tiling and pipeline into a geometry description that determines coverage.

**Ownership boundary**  Store geometric rules that do not depend on CTA, warp, or instructions. The physical mesh is determined by the code generator backend.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Exports generic geometry, tiling, pipelining, and work distribution types | — |
| `layout.py` | Defines matrix order, strides, transposition and swap_ab axis transformations | `Layout`, `MatmulLayout` |
| `schedule.py` | Defines Pipeline, WorkDistribution, MatmulGeometry, and logical coverage counts | `Pipeline`, `WorkDistribution`, `MatmulGeometry` |
| `tiling.py` | Checks positivity in all three block dimensions and divisibility for uniform subtiles | `MatmulTiling` |

## `aic/sched/nvgpu`

**Responsibility**  Determine candidate order and fallback based on target capability, problem, and options.

**Ownership boundary**  New target capabilities are checked in target.py. Cross-architecture selection is handled in select.py. MLIR is not emitted here.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Defines the NVIDIA scheduling policy package | — |
| `select.py` | Selects search, specialized policies and compatible candidates in fallback order | `specialized_schedule`, `use_standalone_search`, `matmul_schedules`, `matmul_candidates`, `_standalone_search` |
| `target.py` | Checks SM100 family compilation targets against devices and distinguishes instruction support from decode eligibility | `NvidiaTarget`, `DeviceProfile`, `supports_sm100_decode`, `require_supported_device`, `resolve_chip`, `native_chip` |

## `aic/sched/nvgpu/common`

**Responsibility**  Define multiple candidate, tiling, scheduling types, and constraints shared across NVIDIA architectures.

**Ownership boundary**  Add shared scheduling fields or candidates here. Single-chip measured thresholds go to smXX.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Shares NVIDIA candidate configurations and settings | — |
| `candidates.py` | Defines preset SIMT tiles and generates candidates | `simt_candidates` |
| `elementwise.py` | Freezes axis allocation and thread tiling | `ElementwiseSchedule`, `elementwise_schedule` |
| `embedding.py` | Assigns table rows to warps | `EmbeddingSchedule`, `embedding_schedule` |
| `group_quant.py` | Chooses group quantization schedule parameters | `GroupQuantSchedule`, `group_quant_schedule` |
| `matmul.py` | Parses tiling overrides and chooses a general GEMM tile | `tile_override`, `matmul_tile` |
| `mma_sync.py` | Selects regular and batch MMA tiling for matrix multiplication | `tensor_core_candidates`, `select_batched`, `tensor_core_tile` |
| `reduction.py` | Selects reduction threads and partitions and checks softmax capacity | `ReductionSchedule`, `reduction_schedules`, `reduction_schedule`, `softmax_fits`, `embedding_warps` |
| `rope.py` | Selects the number of warps per CTA based on head count and grid size | `rope_warps` |
| `schedule.py` | Stores CUDA Matmul candidates, tuning option snapshots and padding rules | `_simt_flags`, `_mma_options`, `SimtSchedule`, `MmaSyncSchedule`, `SingleCtaSchedule`, `PersistentSchedule`, `padded_problem` |
| `tiling.py` | Defines hierarchical tiling in CudaTiling and instruction geometry and CTA groups in MmaConfig | `CudaTiling`, `MmaConfig`, `_check_shape` |
| `attention.py` | Estimates shared memory from target resources and selects head splits and partition counts | `shared_bytes`, `fits_shared_memory`, `select_attention`, `attention_schedule` |

## `aic/sched/nvgpu/sm100`

**Responsibility**  Check SM100 coverage and select tiling, work distribution, pipelines, reduction order and candidate ranking.

**Ownership boundary**  Tiling strategy and cost model are here. Physical validation, planning, and launch geometry are generated into the backend's lowering.py or *_lowering.py corresponding to the compute family.

| File | Responsibility | Definitions |
|---|---|---|
| `__init__.py` | Collects SM100-specific policies | — |
| `attention.py` | Selects the measured SM100 decode specialization | `tuned_decode` |
| `postmix.py` | Selects column parallelism and pipeline stages | `PostmixSchedule`, `postmix_schedule` |
| `rows.py` | Selects SM100 lookup row assignments, group quantization prefetch and PDL special cases | `split_embedding`, `quant_options` |
| `split_topk.py` | Selects candidate lengths and thread blocks | `SplitTopKSchedule`, `split_topk_schedule` |

## `aic/sched/nvgpu/sm100/communication`

**Responsibility**  Define the TP4 support scope and round-robin division of labor.

**Ownership boundary**  Communication order is managed by Module.

| File | Responsibility | Definitions |
|---|---|---|
| `agpush.py` | Checks TP4 eligibility for Push and broadcast and selects the number of polling threads | `validate_push_world`, `push_threads` |
| `oneshot_ar.py` | Defines the number of rows and width supported by OneShot TP4 | — |

## `aic/sched/nvgpu/sm100/hca`

**Responsibility**  Select HCA projection budget, input reduction, and attention tiling.

**Ownership boundary**  The query budget is only used for HCA.

| File | Responsibility | Definitions |
|---|---|---|
| `c128.py` | Queries the support range for C128 normalization and cache write operations | `validate_norm_store` |
| `combine.py` | Selects the HCA combine specialization and a compatible reduction order | `serial_reduction`, `combine_schedule` |
| `core.py` | Selects HCA partition tasks, reduction order and the number of late producers | `validate_partial_mode`, `PartialSchedule`, `partial_schedule`, `core_schedule` |
| `kvgate.py` | Checks KVGate eligibility and chooses a K split that preserves the reference accumulation order | `validate_kvgate`, `split_k` |
| `postmix.py` | Selects HCA Postmix storage order and separate padding work | `postmix_schedule` |
| `projection.py` | Defines the query budget and tiling for QUp, Gate and WoB | `supports_query_budget`, `validate_q_up`, `q_up_schedule`, `gated_schedule` |
| `qk.py` | Selects the warp count and vector width for QK | `qk_schedule` |
| `woa.py` | Selects the WoA pipeline depth and prefetch strategy | `validate_woa`, `woa_schedule` |

## `aic/sched/nvgpu/sm100/matmul`

**Responsibility**  Choose GEMM tiles, pipelines, residency mode and candidate order.

**Ownership boundary**  General geometry is provided by sched/matmul.

| File | Responsibility | Definitions |
|---|---|---|
| `candidates.py` | Recommends and enumerates standalone, fused and MMA alternatives and checks capabilities | `recommended`, `contraction_candidates`, `mma_candidates`, `standalone_candidates`, `_multicast` |
| `fp32.py` | Selects register pairs, FP32 tiles, partition counts and alternatives | `direct_fp32`, `paired_registers`, `medium_split_parts`, `split_fp32`, `select_fp32` |
| `fp8.py` | Selects SM100 FP8 instructions and tiles, decodes explicit programs and determines the number of resident CTA pairs | `select_fp8_gemm`, `choose_pairs`, `fp8_schedule`, `Fp8Schedule`, `decode_fp8` |
| `fp8_cost.py` | Ranks FP8 GEMM candidates using ISL statistics and B200 calibration data | `_Fp8Stmt`, `analyze_fp8`, `pair_count`, `predict_fp8`, `rank_fp8_block`, `select_fp8_block`, `mma_valid`, `predict_mma` |
| `persistent.py` | Computes active CTA pair counts and persistent waves | `PersistentWaves`, `plan_waves`, `balanced_count`, `pair_count` |
| `policy.py` | Handles policies for measured shapes, TF32 multicast and general fallback | `multicast_schedule`, `fallback_tile`, `tensor_core_overridden`, `vector_templates_enabled`, `split_epilogue`, `direct_epilogue` |
| `search.py` | Collects statistics on ISL search candidates, scores them and ranks them | `ranked_mma`, `ranked_schedules`, `_stats`, `_cost`, `_rank` |
| `single_cta.py` | Maintains the catalog of valid single-CTA pipelines and shape restrictions | `supports_pipeline`, `use_long_k`, `fits_medium_grid`, `candidates` |

## `aic/sched/nvgpu/sm100/mhc`

**Responsibility**  Select the parallelism of mHC head, tail, residual, and fused communication.

**Ownership boundary**  Cluster physical binding is handled by mhc_lowering.

| File | Responsibility | Definitions |
|---|---|---|
| `ar.py` | Checks cluster residency and decides whether to use a ninth warp | `MhcSchedule`, `supports_mhc`, `supports_tokens`, `resident`, `mhc_schedule` |
| `head.py` | Selects thread blocks and tiles | `hc_head_schedule`, `HcHeadSchedule` |
| `post.py` | Chooses column tiles | `MhcPostSchedule`, `mhc_post_schedule` |
| `pre.py` | Selects thread blocks and tiles | `mhc_pre_schedule`, `MhcPreSchedule` |
| `tail.py` | Queries the HC tail support range and selects parallelism and PDL | `HcTailSchedule`, `supports_tail_shape`, `hc_tail_schedule` |

## `aic/sched/nvgpu/sm100/mla`

**Responsibility**  Select MLA projection, indexing, caching, and decode strategies.

**Ownership boundary**  Schedule the tail role separately.

| File | Responsibility | Definitions |
|---|---|---|
| `bmm.py` | Checks MLA projection row counts and VC input reuse policy | `supports_bmm_rows`, `vc_direct_input` |
| `core.py` | Determines the MLA partition count, residency budget and distribution of reduction work | `core_schedule`, `pair_combine_columns`, `partial_tiles`, `validate_core_tiles` |
| `indexer_k.py` | Checks Indexer K coverage and supplies a default warp count | `supports_indexer_k` |
| `indexer_policy.py` | Encodes offline policy keys, caches parsed decisions by file content and checks warp counts | `workload`, `_load`, `select` |
| `indexer_q.py` | Chooses the Indexer Q warp count by batch size | `indexer_q_warps` |
| `kvprep.py` | Groups the quantization tasks per row | `schedule_kvprep` |
| `meta.py` | Assigns window tasks to full warp | `schedule_window` |
| `norm_quant.py` | Selects warps per block and dependent launch timing for normalization and quantization | `norm_quant_schedule` |
| `pmqa.py` | Selects persistence, parallelism, work per block and producer unrolling for paged MQA | `validate_occupancy`, `pmqa_schedule`, `pmqa_tiles` |
| `projection.py` | Defines projection roles and pipelines for tail Gate and Output | `validate_mla_role`, `mla_schedule`, `tail_schedule` |
| `rms512.py` | Selects the RMS512 read width based on the number of rows | `rms_load_words` |
| `store.py` | Plans row groups and thread assignments for MLA cache writes | `schedule_store` |
| `topk.py` | Chooses cluster candidates, histograms and bucketing for paged TopK | `TopkPolicy`, `topk_schedule`, `supports_topk` |
| `wk_proj.py` | Checks supported batch sizes for WK projection | `supports_wk_rows` |

## `aic/sched/nvgpu/sm100/mlp`

**Responsibility**  Select partitioning and pipelines for GateUp, Down and SiTU.

**Ownership boundary**  DownAllReduce's release coverage is checked by Lowering.

| File | Responsibility | Definitions |
|---|---|---|
| `down.py` | Checks TP4 eligibility for multi-GPU Down and shares tiling and K splitting with the local path | `validate_down`, `down_schedule` |
| `gate_up.py` | Selects the number of stages based on quantization and row count | `validate_gate_up`, `gate_up_schedule` |
| `situ_quant.py` | Selects the SiTU quantization schedule | `SituQuantSchedule`, `situ_quant_schedule` |

## `aic/sched/nvgpu/sm100/projection`

**Responsibility**  Define shared projection candidates and dispatch by problem type.

**Ownership boundary**  Shared types do not depend on model implementation.

| File | Responsibility | Definitions |
|---|---|---|
| `schedule.py` | Shares eligibility checks for candidate types, row counts and fixed dimensions | `ProjectionSchedule`, `supports_projection_rows`, `validate_gated` |
| `select.py` | Shares role-specific eligibility checks and limits SM counts during automatic dispatch | `_projection_policy`, `validate_projection_problem`, `projection_schedule` |
