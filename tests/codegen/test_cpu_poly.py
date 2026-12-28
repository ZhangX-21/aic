"""Exercise the scheduled CPU function directly so fallback cannot mask an emission failure."""

import islpy as isl
import numpy as np
import pytest
import torch
from mlir import ir
from torch.fx.experimental.proxy_tensor import make_fx

from aic.core.codegen.cpu.emit import emit_function
from aic.importer import import_fx
from aic.targets.cpu.program import compile_kernel, poly_schedule
from aic.core.errors import PolyUnsupported
from aic.sched.poly import build_schedule
from aic.core.linalg import extract


def _run(fn, *args):
    text, shapes = import_fx(make_fx(fn)(*args), args)
    kernel = compile_kernel(poly_schedule(text, tile=3), shapes)
    actual = kernel(*(arg.numpy() for arg in args))
    expected = fn(*args)
    for out, ref in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(out, ref.numpy(), strict=True)


def test_typed_temporaries_and_copies():
    x = torch.arange(-15, 20, dtype=torch.float16).reshape(5, 7)
    _run(lambda a: (a.relu().relu(), a), x)


def test_copy_only():
    _run(lambda a: (a, a), torch.arange(7, dtype=torch.float16))


def test_tiled_reduction_with_constant_and_accumulator():
    a = torch.arange(35, dtype=torch.float32).reshape(5, 7)
    b = torch.arange(28, dtype=torch.float32).reshape(7, 4)
    _run(lambda x, y: (x @ y,), a, b)


def test_slice_of_intermediate_uses_base_and_composes_offsets():
    x = torch.arange(-15, 40, dtype=torch.float32).reshape(5, 11)
    _run(lambda a: (a.relu()[1:5, 2:10][:, 1:6] + 2.0,), x)


def test_slice_output_uses_baseline():
    x = torch.arange(35, dtype=torch.float32).reshape(5, 7)
    text, shapes = import_fx(make_fx(lambda a: a[:, 2:6])(x), [x])
    with pytest.raises(PolyUnsupported, match="slice view is a graph output"):
        poly_schedule(text, tile=3)
    kernel = compile_kernel(text, shapes, schedule="poly")
    out, = kernel(x.numpy())
    np.testing.assert_array_equal(out, x[:, 2:6].numpy(), strict=True)


def test_emission_keeps_temporary_names_local():
    x = torch.zeros(5, 7)
    text, _ = import_fx(make_fx(lambda a: a.relu().relu())(x), [x])
    with ir.Context():
        prog = extract(ir.Module.parse(text))
        ast = isl.AstBuild.from_context(isl.Set("{ : }")).node_from_schedule(build_schedule(prog))
        before = [a.ssa for a in prog.arrays]
        code = emit_function(prog, ast, "twice")
        assert [a.ssa for a in prog.arrays] == before
        assert code == emit_function(prog, ast, "twice")
        mod = ir.Module.parse(code)
        assert mod.operation.verify()
        assert mod.body.operations[0].name.value == "twice"
