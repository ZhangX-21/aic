"""MLIR operation builders and attribute helpers used by AIC.

The package implements the subset needed by import and code generation.
Builders receive a region builder or importer emitter first. Modules that
provide on(builder) also support bound calls. Results follow the operation's
zero, single or multiple result convention.

Affine maps, NVVM attributes and scalar type names are shared helpers.
The compute module registers and emits the native AIC dialect. Fusion owns
rewrites of existing compute regions.
"""
