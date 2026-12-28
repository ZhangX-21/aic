"""Instruction-level code generation for scheduled statements and whole-graph matches.

Use dialect operations with an explicit builder and types from dtypes, for example
arith.muli(b, row, stride, index) and arith.bitcast(b, bits, int32, float32).
Use ICmp for integer predicates. Builders manage constants and structured control flow.

CodegenBuilder provides shared MLIR operations. GPUBuilder adds GPU coordinates,
buffer arguments and function emission for GPU backends.
"""
