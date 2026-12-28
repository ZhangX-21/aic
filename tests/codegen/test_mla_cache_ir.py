"""Whole-call proof, including nested captures and mutations of valid MLIR."""
import pytest
from mlir import ir
from mlir.dialects import arith, linalg, math, tensor

from aic.problems.mla.kvprep import KvPrepProblem
from aic.problems.mla.meta import MetaProblem
from aic.problems.mla.store import StoreProblem
from aic.targets.nvgpu.common.cache import match_cache
from aic.importer.mla.cache import import_cache
from aic.core.errors import PolyUnsupported
from aic.core.codegen.nvgpu.sm100.mla.cache_lowering import lower_store


CASES = {
    "prep_query": KvPrepProblem(3, 1600, 1024, 1e-6, 656, False, False),
    "rotate_pair": 3,
    "prep": KvPrepProblem(3, 1600, 1024, 1e-6, 672, True, False),
    "parts": KvPrepProblem(3, 1600, 1024, 1e-6, 0, False, True),
    "store": StoreProblem(3, 1600, 672, False),
    "quant": StoreProblem(3, 1600, 656, False),
    "scatter": StoreProblem(3, 64, 656, True),
    "expand": (5, 30),
    **dict.fromkeys(("paged", "mapped", "ragged"), MetaProblem(6, 5, 128, 64)),
}


@pytest.fixture
def context():
    with ir.Context(), ir.Location.unknown():
        yield


@pytest.mark.usefixtures("context")
@pytest.mark.parametrize("regions", [True, False])
@pytest.mark.parametrize("role", CASES)
def test_whole_call(role, regions):
    p = CASES[role]
    module = import_cache(role, p, regions=regions)
    assert any(isinstance(op, linalg.GenericOp) for op in operations(module.body))
    assert match_cache(module, role, regions=regions) == p
    with pytest.raises(PolyUnsupported):
        match_cache(module, role, regions=not regions)
    fn, = module.body.operations
    ret = list(fn.entry_block.operations)[-1]
    with ir.InsertionPoint(ret):
        tensor.dim(ret.operands[0], arith.constant(ir.IndexType.get(), 0))
    module.operation.verify()
    with pytest.raises(PolyUnsupported):
        match_cache(module, role, regions=regions)


def operations(block):
    for op in block.operations:
        yield op
        for region in op.regions:
            for child in region.blocks:
                yield from operations(child)


@pytest.mark.usefixtures("context")
@pytest.mark.parametrize("role", CASES)
def test_wrong_computation(role):
    module = import_cache(role, CASES[role], regions=True)
    fn, = module.body.operations
    if role == "expand":
        fn.entry_block.arguments[0].replace_all_uses_with(fn.entry_block.arguments[1])
    elif role in ("mapped", "paged", "ragged"):
        ret = list(fn.entry_block.operations)[-1]
        ret.operands[1] = ret.operands[0]
        # Return a valid but incomplete computation.
        fn.attributes["function_type"] = ir.TypeAttr.get(ir.FunctionType.get(
            fn.type.inputs, [v.type for v in ret.operands]))
    elif role in ("scatter", "prep", "store", "prep_query", "rotate_pair"):
        guard = next(op for op in operations(fn.entry_block)
                     if isinstance(op, arith.CmpIOp) and op.predicate.value == arith.CmpIPredicate.ne)
        guard.attributes["predicate"] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), 0)
    else:
        scale = next(op for op in operations(fn.entry_block)
                     if isinstance(op, arith.ConstantOp) and op.value.value == 448.)
        scale.attributes["value"] = ir.FloatAttr.get(ir.F32Type.get(), 447.)
    module.operation.verify()
    with pytest.raises(PolyUnsupported):
        match_cache(module, role, regions=True)


@pytest.mark.usefixtures("context")
def test_schedule_limit():
    p = StoreProblem(9, 64, 656, True)
    recognized = match_cache(import_cache("store", p), "store")
    assert recognized == p
    with pytest.raises(ValueError):
        lower_store(recognized)


@pytest.mark.usefixtures("context")
@pytest.mark.parametrize("role", ["prep", "prep_query", "scatter", "store"])
def test_zero_slot_guard(role):
    module = import_cache(role, CASES[role])
    fn, = module.body.operations
    guard = [op for op in operations(fn.entry_block)
             if isinstance(op, arith.CmpIOp) and op.predicate.value == arith.CmpIPredicate.ne][-1]
    guard.attributes["predicate"] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), 0)
    module.operation.verify()
    with pytest.raises(PolyUnsupported):
        match_cache(module, role)


@pytest.mark.parametrize("m", range(1, 9))
def test_unique_quant_writers(m):
    plan = lower_store(StoreProblem(m, 1600, 656, True))
    assert plan.grid[0] == m
    lanes = [y * plan.block[0] + x for y in range(plan.grid[1]) for x in range(plan.block[0])]
    assert lanes == list(range(128))
    assert [t // 32 for t in lanes if t % 32 == 0] == list(range(4))
    assert [t for t in lanes if t < 32] == list(range(32))


@pytest.mark.usefixtures("context")
@pytest.mark.parametrize("role", ["prep", "parts"])
@pytest.mark.parametrize("regions", [False, True])
def test_rope_real_fuses_first_product(role, regions):
    module = import_cache(role, CASES[role], regions=regions)
    neg_op, = (op for op in operations(module.body) if isinstance(op, arith.NegFOp))
    real, = (op for op in operations(module.body)
             if isinstance(op, math.FmaOp) and op.operands[2] == neg_op.result)
    x, cosine, _ = real.operands
    product = neg_op.operands[0]
    assert any(isinstance(op, arith.MulFOp) and op.result == product for op in operations(module.body))
    # Recreate the old independently rounded real part with no dead ops.
    with ir.InsertionPoint(real):
        split = arith.subf(arith.mulf(x, cosine), product)
    real.result.replace_all_uses_with(split)
    real.operation.erase()
    neg_op.operation.erase()
    module.operation.verify()
    with pytest.raises(PolyUnsupported):
        match_cache(module, role, regions=regions)


@pytest.mark.usefixtures("context")
@pytest.mark.parametrize("role", ["prep_query", "rotate_pair"])
def test_stage_output_order(role):
    module = import_cache(role, CASES[role], regions=True)
    fn, = module.body.operations
    ret = list(fn.entry_block.operations)[-1]
    first, second = ret.operands
    ret.operands[0], ret.operands[1] = second, first
    fn.attributes["function_type"] = ir.TypeAttr.get(ir.FunctionType.get(
        fn.type.inputs, [second.type, first.type]))
    module.operation.verify()
    with pytest.raises(PolyUnsupported):
        match_cache(module, role, regions=True)
