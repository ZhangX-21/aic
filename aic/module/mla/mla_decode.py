"""Bind a complete decode computation before any side effects."""
import os

import torch

from aic.backend import complete_group, import_fused
from aic.targets.nvgpu.sm100.mla import decode as mla_decode  # noqa: F401 register explicit module implementations
from aic.core.implementations import implementations
from aic.core.errors import LinalgUnsupported
from aic.importer import UnsupportedOp
from aic.importer.mla.decode import graph
from aic.module.runtime import ColdCapture
from aic.sched.nvgpu.target import resolve_chip, supports_sm100_decode
from aic.sched.strategy import CompileMode, compile_mode


def bind(cache, kind, inputs, tuning, eps=None):
    device = inputs[0].device
    chip = resolve_chip(os.getenv("AIC_CHIP"), device)
    if (compile_mode() == CompileMode.POLY or os.getenv("AIC_FUSE", "1") != "1"
            or os.getenv("AIC_MLIR_PRE") == "1"
            or not supports_sm100_decode(torch.cuda.get_device_capability(device), chip)):
        raise ValueError("unsupported MLA decode configuration")
    key = kind, device, chip, tuple((t.dtype, t.shape, t.stride()) for t in inputs), tuning, eps
    if key not in cache:
        if torch.cuda.is_current_stream_capturing():
            raise ColdCapture("warm MLA decode before capture")
        program, dump = import_fused(graph(kind, eps), inputs, kind)
        group = complete_group(program, kind)
        launch = implementations.bind(kind, backend="nvgpu", route="mla_decode", exact=True,
                                      group=group, inputs=inputs, tuning=tuning, dump=dump)
        if launch is None:
            raise ValueError("unsupported MLA layout")
        cache[key] = launch
    return cache[key]


# Catch these only while selecting an implementation, never during execution.
BIND_DECLINED = (ColdCapture, ValueError, UnsupportedOp, LinalgUnsupported, ImportError)


def try_bind(op, *args):
    try:
        return op.bind(*args)
    except BIND_DECLINED:
        return None
