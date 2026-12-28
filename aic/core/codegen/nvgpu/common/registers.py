"""NVIDIA special register reads using the NVVM dialect."""

from aic.core.dialects import nvvm


class RegisterMixin:
    """Read special registers in their native integer types."""

    read_thread_x = nvvm.read_ptx_sreg_tid_x
    read_block_x = nvvm.read_ptx_sreg_ctaid_x
    read_block_y = nvvm.read_ptx_sreg_ctaid_y
    read_block_z = nvvm.read_ptx_sreg_ctaid_z
    read_block_size_x = nvvm.read_ptx_sreg_ntid_x
    read_grid_size_x = nvvm.read_ptx_sreg_nctaid_x
    read_grid_size_y = nvvm.read_ptx_sreg_nctaid_y
    read_grid_size_z = nvvm.read_ptx_sreg_nctaid_z
    read_lane_id = nvvm.read_ptx_sreg_laneid
    read_cluster_rank = nvvm.read_ptx_sreg_cluster_ctarank
    read_clock64 = nvvm.read_ptx_sreg_clock64
    read_global_timer = nvvm.read_ptx_sreg_globaltimer
