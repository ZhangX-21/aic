"""NVIDIA GPU code generation.

generic/ emits elementwise kernels. reduction/ emits row and column reductions. templates/ hosts whole-graph
emitters. matmul/ lowers and emits products with the SIMT,
mma.sync and tcgen05 backends. epilogue/ applies fused expressions to register values.
common/ provides kernel building blocks. attention/ reuses the split-KV kernels in sm80/mla.py.
sm100/ contains architecture-specific implementations. spec.py defines the kernel artifact shared with targets.
"""
