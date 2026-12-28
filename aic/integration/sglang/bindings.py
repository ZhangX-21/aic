"""Optional SGLang calls. Importing AIC does not require SGLang schemas."""
import os

from aic.importer.registry import register


# Independent calls can be installed even if whole-graph compilation declines.
# Each resolver checks its own options and returns a callable that owns fallback.
@register("sglang.module_mlp.default", name="mlp_module")
def _mlp(node):
    if os.getenv("AIC_MLP_MODULE") == "1":
        from aic.module.mlp import decode_mlp
        return decode_mlp


@register("sglang.module_attention.default", name="hca_module")
def _attention(node):
    if os.getenv("AIC_HCA_TAIL") == "1" or os.getenv("AIC_MLA_TAIL") == "1":
        from aic.module.hca import aic_module_attention
        return aic_module_attention


@register("sglang.halops_fused_all_reduce_mhc.default", name="fuse_mhc")
def _mhc(node):
    if os.getenv("AIC_FUSE_MHC") == "1":
        from aic.module.mhc import aic_fused_all_reduce_mhc
        return aic_fused_all_reduce_mhc
