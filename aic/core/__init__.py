"""Low level of aic, shared by its stages:
    errors.py  shared exceptions for unsupported compilation paths
    linalg.py  shared Linalg statements and operand maps, before scheduling
    contraction.py  shared contraction and epilogue implementation analysis
    statement_lowering.py  statement inlining and layout checks
    ir/        IR construction (OpBuilder, the dialect binding), the counterpart of mlir/IR
    dialects/  one builder module per MLIR dialect aic emits (arith, math, math_ext, linalg, tensor, affine_map)
    codegen/   emits CPU functions and GPU kernels from scheduled statements and physical plans
"""
