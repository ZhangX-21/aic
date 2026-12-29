# P2 reduction with Mul + Sum + ReLU

## Inputs and expected groups

`torch.relu((x * w).sum(-1))`, FP32 with x[1024,4096] and w[4096]. Root is sum, iteration domain (m,k), reduction axis k, output (m). Expected kind is `sum`, with members in order mul, sum, relu.

## Implementation and rejection cases

1. [Reduction](../../../../../aic/fusion/iteration.py) first absorbs the downstream ReLU that reads sum[m]. It then checks for a unique upstream Mul producer. The product is read at (m,k) with identity indexing. The external w[k] can broadcast.
2. If the graph also returns the product, preserve Mul. For statistics broadcast from [m,1] to [m,k], P2 accepts compatible BROADCAST edges. Check that the backend absorbs the computation before claiming that writeback disappeared. Upstream collection stops when there are two region producers.
3. Evaluate Poly's reduction tiling by reduction width, number of rows, and layout. Refer to [reduction scheduling](../../../../../aic/sched/nvgpu/common/reduction.py) and [reduction emission](../../../../../aic/core/codegen/nvgpu/reduction/kernel.py). Combine multiplications during loading. Perform ReLU after full statistics. Maintain accumulation type and rounding boundaries. Check tail block mask and cross-block synchronization.

## Validation

Run the [shared commands](../validation.md). `test_iteration_rules` checks membership for this example. The reduction in `test_poly_execution_with_groups` takes an addition as input. Test the multiplication chain against a numerical reference separately. Include odd widths and inputs with cancellation. Check reduction error, effective bandwidth, product materialization and other callers of shared reduction components.
