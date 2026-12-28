"""Verify whole regions, including definitions emitted outside a callback's local block."""

import pytest
from mlir import ir

from aic.core.codegen.nvgpu.common.kernel import KernelBuilder, module
from aic.core.dialects import arith, memref, scf
from aic.core.dtypes import index, int1, int32
from aic.core.ir.builder import NamedResults, OpBuilder
from scripts.probe_dialects import verify


@pytest.mark.parametrize("outer_in_else", [False, True])
def test_child_reservation_precedes_outer_allocation(outer_in_else):
    parent = OpBuilder()

    def local(child):
        child.reserve(["%r1"])
        return arith.const(NamedResults(child.lines, ["%r1"]), 7, int32)

    def then_body(child):
        x = local(child)
        if not outer_in_else:
            y = arith.const(parent, 3, int32)
            assert x != y
            arith.addi(child, x, y, int32)

    def else_body(child):
        y = arith.const(parent, 3, int32)
        x = local(child)
        assert x != y
        arith.addi(child, x, y, int32)

    scf.if_(parent, "%cond", then_body, else_body if outer_in_else else None)
    assert parent.lines[0] == "%r2 = arith.constant 3 : i32"
    with ir.Context():
        verify(parent.lines, {"%cond": int1})


@pytest.mark.parametrize("nested", [False, True])
def test_constant_pool_survives_failed_region(nested):
    b = KernelBuilder([int1, int32])
    cond, x = b.args
    discarded = []

    def fail():
        discarded.append(arith.addi(b, x, b.i32(7), int32))
        raise RuntimeError("abort")

    def retry():
        with pytest.raises(RuntimeError, match="abort"):
            b.if_(cond, fail)
        pooled = b.i32(7)
        result = arith.addi(b, x, pooled, int32)
        assert result != pooled and result not in discarded

    if nested:
        b.if_(cond, retry)
    else:
        retry()
    body = b.body_lines()
    assert body[0] == "%r1 = arith.constant 7 : i32"
    assert sum("arith.constant" in line for line in body) == 1
    assert sum("scf.if" in line for line in body) == int(nested)
    assert [s for s in body if "arith.addi" in s] == [("  " if nested else "") + "%r3 = arith.addi %arg2, %r1 : i32"]
    with ir.Context():
        assert ir.Module.parse(module([b.func("retry")])).operation.verify()


def test_constant_pool_and_function_share_definitions():
    b = KernelBuilder()
    pooled = b.i32(7)
    with pytest.raises(ValueError, match="duplicate SSA"):
        b.reserve([pooled])
    result = arith.addi(b, pooled, pooled, int32)
    with pytest.raises(ValueError, match="duplicate SSA"):
        b.constants.reserve([result])
    with ir.Context():
        assert ir.Module.parse(module([b.func("shared")])).operation.verify()


def test_incremental_scope_restored_after_failed_entry():
    b = scf.RegionBuilder()
    out = arith.const(b, 1, int32)
    b.begin_if("%cond")
    with pytest.raises(ValueError, match="duplicate SSA"):
        b.begin_if("%cond", [out], [int32])
    arith.const(b.bind("%local"), 2, int32)
    b.otherwise()
    arith.const(b.bind("%local"), 3, int32)
    b.end()
    arith.const(b.bind("%local"), 4, int32)
    with ir.Context():
        verify(b.lines, {"%cond": int1})


@pytest.mark.parametrize("op", ["if", "for", "execute_region"])
@pytest.mark.parametrize("bound", [False, True], ids=["automatic", "bound"])
def test_region_result_binding_shares_parent_names(op, bound):
    b = scf.RegionBuilder()
    x = arith.const(b, 2, int32)
    target = b.bind("%out") if bound else b
    inputs = {}
    if op == "if":
        inputs = {"%cond": int1}
        result = scf.if_(target, "%cond", lambda c: arith.const(c, 3, int32), lambda c: x, [int32])
    elif op == "for":
        inputs = {"%lo": index, "%hi": index, "%step": index}
        result = scf.for_(target, "%lo", "%hi", "%step",
                          lambda c, iv, carry: arith.addi(c, carry, carry, int32), [(x, int32)])
    else:
        result = scf.execute_region(target, lambda c: arith.const(c, 3, int32), [int32])
    assert result.ty == int32
    if bound:
        assert result == "%out"
    final = arith.addi(b, result, x, int32)
    with ir.Context():
        verify(b.lines, inputs)
    assert final == ("%r3" if bound else "%r4")


def test_bound_region_respects_explicit_names_and_outer_emission():
    b = scf.RegionBuilder()
    target = b.bind("%r1", "%r2")

    def body(child):
        with pytest.raises(ValueError, match="duplicate SSA"):
            child.reserve(["%r1"])
        outer = arith.const(b, 1, int32)
        inner = arith.addi(child, outer, outer, int32)
        assert (outer, inner) == ("%r3", "%r4")
        return inner, outer

    results = scf.execute_region(target, body, [int32, int32])
    assert results == ("%r1", "%r2")
    assert arith.addi(b, *results, int32) == "%r5"
    with ir.Context():
        verify(b.lines, {})


@pytest.mark.parametrize("cross_branch", [False, True])
def test_outer_binding_during_pending_region(cross_branch):
    b = scf.RegionBuilder()

    def outer():
        with pytest.raises(ValueError, match="duplicate SSA"):
            arith.const(b.bind("%r1"), 2, int32)

    def first(child):
        assert arith.const(child, 1, int32) == "%r1"
        if not cross_branch:
            outer()

    scf.if_(b, "%cond", first, (lambda _: outer()) if cross_branch else None)
    # Once the if is placed, a subsequent definition cannot shadow its contents.
    arith.const(b.bind("%r1"), 3, int32)
    with ir.Context():
        verify(b.lines, {"%cond": int1})


def test_failed_bound_callback_can_be_retried():
    b = scf.RegionBuilder()

    def fail(child):
        arith.const(child, 1, int32)
        arith.const(b, 2, int32)
        raise RuntimeError("abort")

    with pytest.raises(RuntimeError, match="abort"):
        scf.execute_region(b.bind("%out"), fail, [int32])
    assert b.lines == ["%r2 = arith.constant 2 : i32"]
    result = scf.execute_region(b.bind("%out"), lambda child: arith.const(child, 3, int32), [int32])
    assert result == "%out"
    with ir.Context():
        verify(b.lines, {})


@pytest.mark.parametrize("incremental", [False, True])
def test_binding_cannot_write_to_a_finished_block(incremental):
    b = scf.RegionBuilder()
    pending = []
    if incremental:
        b.begin_if("%cond")
        pending.append(b.bind("%local"))
        b.end()
    else:
        scf.if_(b, "%cond", lambda c: pending.append(NamedResults(c, ["%local"])))
    before = b.lines.copy()
    with pytest.raises(ValueError, match="scope|block"):
        arith.const(pending[0], 1, int32)
    assert b.lines == before
    arith.const(b.bind("%local"), 2, int32)
    with ir.Context():
        verify(b.lines, {"%cond": int1})


def test_bound_immediates_belong_to_the_final_op():
    b = scf.RegionBuilder()
    with pytest.raises(ValueError, match="arity"):
        arith.addi(b.bind("%r1", "%extra"), "%x", 1, int32)
    assert not b.lines
    total = arith.addi(b.bind("%r1"), "%x", 1, int32)
    same = arith.cmpi(b.bind("%same"), "eq", 2, 3, int32)
    assert total == "%r1" and same == "%same"
    assert b.lines[1].startswith("%r1 = arith.addi %x, %r")
    assert b.lines[-1].startswith("%same = arith.cmpi eq, %r")
    with ir.Context():
        verify(b.lines, {"%x": int32})


def test_named_no_op_cannot_return_an_unbound_result():
    b = scf.RegionBuilder()
    x = arith.const(b, 2, int32)
    assert arith.cast(b, x, int32) == x
    with pytest.raises(ValueError, match="bind"):
        arith.cast(b.bind("%out"), x, int32)
    arith.const(b.bind("%out"), 3, int32)
    with ir.Context():
        verify(b.lines, {})


def test_named_region_protects_outer_emission_and_its_own_name():
    b = scf.RegionBuilder()

    def body(child):
        local = arith.const(child, 1, int32)
        for name in (local, "%out"):
            with pytest.raises(ValueError, match="duplicate SSA"):
                b.bind(name)
        extra = arith.addi(b.bind("%extra"), "%x", 1, int32)
        return arith.addi(child, local, extra, int32)

    scf.execute_region(b.bind("%out"), body, [int32])
    with ir.Context():
        verify(b.lines, {"%x": int32})


def test_nested_failure_discards_only_the_aborted_scope():
    b = scf.RegionBuilder()

    def fail(child):
        arith.const(NamedResults(child, ["%discarded"]), 3, int32)
        raise RuntimeError("abort")

    def success(child):
        arith.const(NamedResults(child, ["%inner"]), 1, int32)

    def outer(child):
        with pytest.raises(RuntimeError, match="abort"):
            scf.if_(child, "%cond", fail)
        arith.const(b.bind("%discarded"), 5, int32)
        scf.if_(child, "%cond", success)
        with pytest.raises(ValueError, match="duplicate SSA"):
            b.bind("%inner")
        arith.addi(b.bind("%sum"), "%discarded", 1, int32)

    scf.if_(b, "%cond", outer)
    with ir.Context():
        verify(b.lines, {"%cond": int1})


def test_binding_an_operation_with_several_helpers():
    b = scf.RegionBuilder()
    result = arith.all_of(b.bind("%all"), iter(["%a", None, "%b", "%c"]))
    assert result == "%all" and result.ty == int1
    with ir.Context():
        verify(b.lines, dict.fromkeys(["%a", "%b", "%c"], int1))


def test_codegen_binding_uses_current_block():
    b = KernelBuilder([int1])
    cond, = b.args

    def branch():
        arith.const(NamedResults(b, ["%local"]), 1, int32)
        with pytest.raises(ValueError, match="duplicate SSA"):
            b.if_(cond, lambda: arith.const(NamedResults(b, ["%local"]), 2, int32))

    b.if_(cond, branch, branch)
    assert sum(line.startswith("  %local =") for line in b.lines) == 2
    with ir.Context():
        assert ir.Module.parse(module([b.func("lexical")])).operation.verify()


@pytest.mark.parametrize("failure", ["terminator", "binding"])
def test_failed_region_validation_does_not_publish_names(failure):
    b = scf.RegionBuilder()

    def local(child):
        return arith.const(NamedResults(child, ["%scratch"]), 7, int32)

    def outer(child):
        if failure == "terminator":
            with pytest.raises(ValueError, match="alloca_scope.return"):
                memref.alloca_scope(child, local)
        else:
            with pytest.raises(ValueError, match="arity"):
                scf.execute_region(NamedResults(child, ["%out", "%extra"]), local, [int32])
        assert child.lines == []
        x = arith.const(b.bind("%scratch"), 1, int32)
        y = arith.const(b.bind("%out"), 2, int32)
        arith.addi(child, x, y, int32)

    scf.if_(b, "%cond", outer)
    with ir.Context():
        verify(b.lines, {"%cond": int1})


@pytest.mark.parametrize("allocate", ["reserve", "fresh"])
@pytest.mark.parametrize("abort", [False, True])
def test_codegen_local_names_follow_the_active_block(allocate, abort):
    b = KernelBuilder([int1])
    cond, = b.args
    used = []

    def branch():
        if allocate == "reserve":
            b.reserve(["%local"])
            used.append("%local")
        else:
            used.append(b.fresh())
        if abort:
            raise RuntimeError("abort")

    if abort:
        with pytest.raises(RuntimeError, match="abort"):
            b.if_(cond, branch)
        assert not b.lines
    else:
        b.if_(cond, branch, branch)
    arith.const(NamedResults(b, [used[0]]), 2, int32)
    with ir.Context():
        assert ir.Module.parse(module([b.func("local_names")])).operation.verify()


def test_bound_incremental_yield_records_both_branches():
    b = scf.RegionBuilder()
    b.begin_if("%cond", ["%out"], [int32])
    scf.yield_(b.bind(), [("%x", int32)])
    b.otherwise()
    scf.yield_(b.bind(), [("%y", int32)])
    b.end()
    with ir.Context():
        verify(b.lines, {"%cond": int1, "%x": int32, "%y": int32})


@pytest.mark.parametrize("results", [[], [int32]])
def test_bound_callback_yield_is_the_only_terminator(results):
    b = OpBuilder()

    def body(child):
        scf.yield_(NamedResults(child, []), [("%x", int32)] if results else ())

    scf.execute_region(b, body, results)
    assert sum("scf.yield" in line for line in b.lines) == 1
    with ir.Context():
        verify(b.lines, {"%x": int32})


def test_bound_terminator_still_checks_owner():
    b = scf.RegionBuilder()
    b.begin_if("%cond")
    with pytest.raises(ValueError, match="cannot terminate"):
        scf.condition(b.bind(), "%cond")
    assert not b.frames and not b.lines


@pytest.mark.parametrize("op", ["while", "atomic"])
def test_committed_block_headers_preserve_local_definitions(op):
    b = scf.RegionBuilder()

    def local(r, x):
        return arith.addi(NamedResults(r, ["%inside"]), x, x, int32)

    def body(child):
        if op == "while":
            scf.while_(child, [("%x", int32)], lambda r, v: ("%cond", v), local, [int32])
        else:
            memref.generic_atomic_rmw(child, ("%buf", "memref<i32>"), [], local)
        # The ancestor still inserts before the enclosing if.
        with pytest.raises(ValueError, match="duplicate SSA"):
            b.bind("%inside")
        arith.const(NamedResults(child, ["%inside"]), 1, int32)

    scf.if_(b, "%cond", body)
    arith.const(b.bind("%inside"), 2, int32)
    with ir.Context():
        verify(b.lines, {"%cond": int1, "%x": int32, "%buf": "memref<i32>"})


def test_assembly_failure_leaves_no_result_definition():
    b = scf.RegionBuilder()

    def interrupted():
        yield "  test.partial"
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        b.create("test.interrupted", region=interrupted())
    assert not b.has_definitions() and not b.lines
    arith.const(b.bind("%r1"), 1, int32)
    assert arith.const(b, 2, int32) == "%r2"
    with ir.Context():
        verify(b.lines, {})
