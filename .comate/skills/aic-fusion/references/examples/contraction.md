# P1 contraction epilogue with Matmul + Add + ReLU

## Inputs and expected groups

`torch.relu(x @ w + b)` with FP32 inputs x[256,4096], w[4096,256], and b[256]. The root is matmul, output domain (m,n), and contraction axis k. Expected kind is `matmul`, with members in order matmul, add, relu.

## Implementation and rejection cases

1. [Contraction](../../../../../aic/fusion/iteration.py) follows the unique consumer downstream. The product and addition use (m,n) indexing. The external bias b broadcasts along (n). Reuse the general checks. No activation-specific P0 registration is needed.
2. When returning both the product and activation results, stop P1 and allow the remaining Add and ReLU operations to be handled by P3. When column bias is changed to [M,1], even if the general grouping holds, verify whether the [element-wise epilogue](../../../../../aic/core/contraction.py) is supported.
3. Verify the tiling, initial values, workspace, and epilogue entry points of the [Matmul implementation](../../../aic-operator/references/examples/matmul/example.md). Split-K must add bias once and execute ReLU once after full summation. Construct parts with opposite signs that mutually cancel to prevent premature truncation.

## Validation

Use the [three-way GPU comparison](../../../aic-kernel-optimize/references/examples/matmul-epilogue.md) to check the main kernel, reduction and separate execution. Run the [shared commands](../validation.md), especially `test_broadcast_and_shared_output`. For Split-K, check both the product and reduction stages. The FP32 partial-sum workspace uses `parts × M × N × 4` bytes. Record the actual parts, total time for both kernels, arithmetic intensity, throughput and extra traffic. If the epilogue changes, also retest the original paths without bias and without activation.
