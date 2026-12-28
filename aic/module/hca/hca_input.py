"""Bind closed input regions before any state mutation."""
import os

from aic.backend import complete_group, import_fused, read_fused
from aic.targets.nvgpu.sm100.hca import input as hca_input  # noqa: F401
from aic.core.implementations import implementations
from aic.importer.hca.input import graph
from aic.sched.nvgpu.target import resolve_chip
from aic.sched.strategy import CompileMode, compile_mode


def _check_target():
    if (compile_mode() == CompileMode.POLY or os.getenv("AIC_FUSE", "1") != "1"
            or os.getenv("AIC_MLIR_PRE") == "1"
            or resolve_chip(os.getenv("AIC_CHIP")) not in ("sm_100", "sm_100a", "sm_100f")):
        raise ValueError("unsupported HCA compilation configuration")


def bind(kind, inputs, tuning):
    _check_target()
    program, dump = import_fused(graph(kind), inputs, kind)
    return _select(kind, program, dump, inputs=inputs, tuning=tuning)


def bind_rows(kind, problem, parameters=()):
    from aic.importer.hca.cache import import_rows

    _check_target()
    if kind in ("hca_qkv", "hca_qnorm"):
        text = import_rows(kind, problem.tokens, problem.stride, *parameters)
    elif kind == "hca_store":
        text = import_rows(kind, problem.rows, kv_eps=problem.eps)
    else:
        rows = problem.compress if kind == "hca_compress" else problem.write
        text = import_rows(kind, rows)
    program, dump = read_fused(text, kind, chip=resolve_chip())
    return _select(kind, program, dump, tuning=(problem, parameters))


def _select(kind, program, dump, **options):
    group = complete_group(program, kind)
    launch = implementations.bind(kind, backend="nvgpu", route="hca_input", exact=True,
                                  group=group, dump=dump, **options)
    if launch is None:
        raise ValueError("unsupported HCA input layout")
    return launch
