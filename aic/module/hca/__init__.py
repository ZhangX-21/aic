"""Compatibility entry for the public HCA binding and guarded FX dispatch."""

from .hca_tail import HcaOutput, HcaSplit, HcaTailBinding, aic_module_attention, set_hca_module_resolver

__all__ = ["HcaOutput", "HcaSplit", "HcaTailBinding", "aic_module_attention", "set_hca_module_resolver"]
