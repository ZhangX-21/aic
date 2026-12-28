"""Local semantic contract of the fused mHC junction."""

from dataclasses import replace

import pytest

from aic.targets.nvgpu.linalg import read_linalg
from aic.problems.mhc.ar import MhcProblem
from aic.targets.nvgpu.common.contracts import match_mhc_ar
from aic.importer.mhc.allreduce import import_mhc_ar
from aic.core.errors import PolyUnsupported

SCALARS = (1e-6, 2e-6, 3e-6, 1.75, 2, 4e-6)


@pytest.mark.parametrize("regions", [True, False])
@pytest.mark.parametrize("tokens,world", [(1, 0), (6, 4), (7, 4)])
@pytest.mark.parametrize("comb,logits", [(False, False), (True, False), (False, True), (True, True)])
def test_junction(regions, tokens, world, comb, logits):
    p = MhcProblem(tokens, world, comb, logits)
    source = import_mhc_ar(p, SCALARS, regions=regions)
    prog = read_linalg(source)
    assert match_mhc_ar(prog, p, SCALARS) == p
    assert bool(prog.groups) == regions
    for other in (replace(p, return_logits=not logits), replace(p, comb_logits=not comb)):
        with pytest.raises(PolyUnsupported):
            match_mhc_ar(prog, other, SCALARS)
    with pytest.raises(PolyUnsupported):
        match_mhc_ar(prog, p, (*SCALARS[:-1], 5e-6))
    prog.stmts.append(prog.stmts[-1])
    with pytest.raises(PolyUnsupported):
        match_mhc_ar(prog, p, SCALARS)


@pytest.mark.parametrize("index", [0, 1, 2, 3, 4, 5])
def test_junction_outputs(index):
    p = MhcProblem(6, 4, True, False)
    prog = read_linalg(import_mhc_ar(p, SCALARS, regions=False))
    args = [v for v in prog.arrays if v.is_arg]
    st = next(st for st in prog.stmts if st.out.array is args[8 + index])
    st.out.array = args[8 + (index + 1) % 6]
    with pytest.raises(PolyUnsupported):
        match_mhc_ar(prog, p, SCALARS)


def test_junction_arithmetic():
    p = MhcProblem(6, 4, False, True)
    prog = read_linalg(import_mhc_ar(p, SCALARS, regions=True))
    st = prog.stmts[0]
    st.nondefault_arith.add(st.body[0][0])
    with pytest.raises(PolyUnsupported):
        match_mhc_ar(prog, p, SCALARS)
    st.nondefault_arith.clear()
    st.ins[-1].dims[1] = ("c", 0)
    with pytest.raises(PolyUnsupported):
        match_mhc_ar(prog, p, SCALARS)


@pytest.mark.parametrize("repeat", [1, 20, 64])
def test_junction_sinkhorn(repeat):
    p = MhcProblem(6, 4, True, False)
    options = (*SCALARS[:4], repeat, SCALARS[-1])
    source = import_mhc_ar(p, options, regions=True)
    prog = read_linalg(source, fuse_special=True)
    assert match_mhc_ar(prog, p, options) == p
    with pytest.raises(PolyUnsupported):
        match_mhc_ar(prog, p, (*SCALARS[:4], repeat + 1, SCALARS[-1]))
    # A changed row/column normalization order must not bind.
    prog.stmts[1].ins[1].dims = [0, ("c", 0), 2]
    with pytest.raises(PolyUnsupported):
        match_mhc_ar(prog, p, options)


@pytest.mark.parametrize("change", ["scale", "capture", "offset", "gram", "output"])
def test_junction_rejects_wrong_source(change):
    p = MhcProblem(6, 4, False, True)
    prog = read_linalg(import_mhc_ar(p, SCALARS, regions=True))
    if change == "scale":
        key = next(k for k, v in prog.integer_constants.items() if v == ("i32", 31))
        prog.integer_constants[key] = ("i32", 32)
    elif change == "capture":
        prog.stmts[-2].captures = ()
    elif change == "offset":
        prog.stmts[7].ins[0].array.view[1][1] = 0
    elif change == "gram":
        prog.stmts[10].ins[5].dims = [0, ("c", 1), ("c", 0)]
    else:
        prog.groups[0] = replace(prog.groups[0], outputs=prog.groups[0].outputs[::-1])
    with pytest.raises(PolyUnsupported):
        match_mhc_ar(prog, p, SCALARS)


def test_invalid_mhc_before_schedule(monkeypatch):
    from aic.targets.nvgpu.sm100 import mhc

    p = MhcProblem(1, 0, False, False)
    prog = read_linalg(import_mhc_ar(p, SCALARS, regions=True))
    prog.stmts[-1].yield_name = "wrong"
    monkeypatch.setattr(mhc, "mhc_schedule", lambda p: pytest.fail("premature schedule"))
    with pytest.raises(PolyUnsupported):
        mhc.bind_mhc(problem=p, scalars=SCALARS, binding=None, program=prog)
