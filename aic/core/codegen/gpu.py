"""GPU kernel construction shared by backends using the MLIR GPU dialect."""

from functools import partialmethod

from aic.core.codegen.builder import CodegenBuilder
from aic.core.dialects import gpu
from aic.core.ir.builder import OpBuilder, Value


class GPUBuilderMixin:
    """Thread, block and cluster queries return MLIR index values."""

    thread_x_index = partialmethod(gpu.thread_id, "x")
    thread_y_index = partialmethod(gpu.thread_id, "y")
    thread_z_index = partialmethod(gpu.thread_id, "z")
    block_x_index = partialmethod(gpu.block_id, "x")
    block_y_index = partialmethod(gpu.block_id, "y")
    block_z_index = partialmethod(gpu.block_id, "z")

    # Cluster coordinates within the grid and block coordinates within a cluster.
    cluster_x_index = partialmethod(gpu.cluster_id, "x")
    cluster_y_index = partialmethod(gpu.cluster_id, "y")
    cluster_z_index = partialmethod(gpu.cluster_id, "z")
    cluster_block_x_index = partialmethod(gpu.cluster_block_id, "x")
    cluster_block_y_index = partialmethod(gpu.cluster_block_id, "y")
    cluster_block_z_index = partialmethod(gpu.cluster_block_id, "z")

    # Count clusters per grid and blocks per cluster along each axis.
    cluster_count_x = partialmethod(gpu.cluster_dim, "x")
    cluster_count_y = partialmethod(gpu.cluster_dim, "y")
    cluster_count_z = partialmethod(gpu.cluster_dim, "z")
    cluster_size_x = partialmethod(gpu.cluster_dim_blocks, "x")
    cluster_size_y = partialmethod(gpu.cluster_dim_blocks, "y")
    cluster_size_z = partialmethod(gpu.cluster_dim_blocks, "z")


class GPUBuilder(CodegenBuilder, GPUBuilderMixin):
    """Allocate typed arguments in gpu.func order, followed by workgroup and private buffers."""

    def __init__(self, args=(), workgroup=(), private=(), *, workgroup_attrs=None):
        super().__init__(args)
        self.workgroup_types = list(workgroup)
        self.workgroup_attrs = workgroup_attrs
        self.private_types = list(private)
        self.workgroup = [Value(self.fresh("arg"), ty) for ty in self.workgroup_types]
        self.private = [Value(self.fresh("arg"), ty) for ty in self.private_types]

    def bind_arrays(self, arrays):
        """Map program array names to typed memrefs in launch order, excluding trailing scalar arguments."""
        return {array.name: (arg, arg.ty) for array, arg in zip(arrays, self.args[:len(arrays)], strict=True)}

    def func(self, name, *, attrs=None):
        """Emit a GPU kernel with optional target-specific attributes."""
        top = OpBuilder()

        def body(region, *names):
            assert list(names) == self.args + self.workgroup + self.private, (names, self.args)
            region.lines.extend(self.body_lines())

        gpu.func(top, name, self.arg_types, body, kernel=True, workgroup=self.workgroup_types, private=self.private_types,
                 attrs=attrs or None, workgroup_attrs=self.workgroup_attrs)
        return "\n".join(top.lines) + "\n"
