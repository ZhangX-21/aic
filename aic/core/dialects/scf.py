"""Builders for the SCF dialect ops (third_party/llvm-project/mlir/include/mlir/Dialect/SCF/IR/SCFOps.td), one per op, printed as
SCF.cpp prints them.

Loop-carried values, inits and outputs are (ssa, type) pairs. Every op with a region takes body callbacks:
body(region_builder, *block arguments) emits the region's ops and returns the values its terminator passes on (None for none),
and the builder writes the terminator (scf.yield, scf.condition, scf.reduce) where the printer shows it. The one exception is
scf.forall: as in MLIR, its terminator scf.forall.in_parallel has a region of its own, which the body emits with
forall_in_parallel when the loop has shared outputs.
"""

import sys
from dataclasses import dataclass

from ..dtypes import index, int1
from ..ir import asm
from ..ir.builder import (
    BoundDialect, NamedResults, OpBuilder, check_operands, current_block, nested_region, operand_list, region_group,
    region_operands, typed_results, unpack_operands,
)


def on(builder):
    """This dialect bound to `builder`: scf.on(builder).for_(lb, ub, step, body) is scf.for_(builder, lb, ub, step, body)."""
    return BoundDialect(sys.modules[__name__], builder)


def _as_tuple(values):
    return () if values is None else tuple(values) if isinstance(values, (tuple, list)) else (values,)


def _arrow_types(types):
    """printOptionalArrowTypeList: ` -> T`, ` -> (T0, T1)`, nothing for no types."""
    if not types:
        return ""
    return f" -> {types[0]}" if len(types) == 1 else f" -> ({', '.join(types)})"


def _yielding(body, types, always):
    """A region body that ends with scf.yield of what `body` returns, typed `types`; without values, the yield is written only
    when the printer shows it (`always`)."""
    def region_body(region, *arguments):
        region._scf_terminator = "scf.yield"
        region._scf_results = tuple(types)
        values = _as_tuple(body(region, *arguments))
        if hasattr(region, "_scf_yield_end"):
            if region._scf_yield_end != len(region.lines) or values:
                raise ValueError("scf.yield must be the only terminator")
            return
        operands = region_operands("scf.yield", values, types)
        if operands or always:
            yield_(region, operands)
    return region_body


# --- terminators ---------------------------------------------------------------------------------------------------

def _require_terminator(builder, op):
    # A standalone builder may supply a fragment for an externally owned region.
    block = current_block(builder)
    if isinstance(block, RegionBuilder) and block.frames:
        if op != "scf.yield":
            block._restore()
            raise ValueError(f"{op} cannot terminate an incremental scf.if or scf.for")
    elif hasattr(block, "_scf_terminator") and block._scf_terminator != op:
        raise ValueError(f"{op} is not allowed here, expected {block._scf_terminator}")
    return block


def _implicit_terminator(region, body, *args):
    # These callbacks return operands. Only their owner emits the terminator.
    region._scf_terminator = "callback results"
    values = _as_tuple(body(region, *args))
    del region._scf_terminator
    return values


def yield_(builder, values=()):
    """scf.yield; values: (ssa, type) pairs."""
    block = _require_terminator(builder, "scf.yield")
    if isinstance(block, RegionBuilder) and block.frames:
        return block._emit_yield(builder, values)
    if hasattr(block, "_scf_results"):
        if hasattr(block, "_scf_yield_end"):
            raise ValueError("duplicate scf.yield")
        result = _checked_yield(builder, values, block._scf_results)
        block._scf_yield_end = len(block.lines)
        return result
    return _checked_yield(builder, values, None)


def _checked_yield(builder, values, expected):
    values = tuple(values)
    operands = operand_list("scf.yield", values)
    if expected is not None and len(values) != len(expected):
        raise ValueError(f"scf.yield expected {len(expected)} values, got {len(values)}")
    return builder.create(f"scf.yield {operands}" if operands else "scf.yield", results=0)


def condition(builder, condition_value, args=()):
    """scf.condition: end of an scf.while `before` region; continue while condition_value, passing args ((ssa, type) pairs)."""
    _require_terminator(builder, "scf.condition")
    operands = operand_list("scf.condition", args)
    shown = f" {operands}" if operands else ""
    return builder.create(f"scf.condition({condition_value}){shown}", results=0)


def reduce_return(builder, result, ty):
    _require_terminator(builder, "scf.reduce.return")
    return builder.create(f"scf.reduce.return {result} : {ty}", results=0)


def reduce(builder, operands=(), reductions=()):
    """scf.reduce: the terminator of scf.parallel; operands: (ssa, type) pairs, reductions: per operand, combine(region_builder,
    lhs, rhs) returning their combination (the builder writes scf.reduce.return)."""
    _require_terminator(builder, "scf.reduce")
    operands = tuple(operands)
    shown = operand_list("scf.reduce", operands)
    if len(operands) != len(reductions):
        raise ValueError("scf.reduce requires one reduction per operand")
    regions = []
    with region_group(builder) as build:
        for (_, ty), combine in zip(operands, reductions, strict=True):
            def reduction_body(region, lhs, rhs, combine=combine, ty=ty):
                result = _implicit_terminator(region, combine, lhs, rhs)
                (operand,) = region_operands("scf.reduce.return", result, [ty])
                reduce_return(region, *operand)
            arguments, lines, _ = build(reduction_body, argument_types=[ty, ty])
            lines.insert(0, asm.block_header(arguments, [ty, ty]))
            regions.append(lines)
    head = f"scf.reduce({shown})" if operands else "scf.reduce"
    if not regions:
        return builder.create(head, results=0)
    return builder.create(head, results=0, region=regions[0], other_regions=[(", ", r) for r in regions[1:]])


# --- loops ---------------------------------------------------------------------------------------------------------

def for_(builder, lower, upper, step, body, iter_args=(), unsigned=False, induction_type=None):
    """scf.for %iv = lower to upper step step; body(region_builder, iv, *iter values) returns the next iter values.
    iter_args: (init ssa, type) pairs; induction_type: the bounds' type when not index. Returns the final iter values."""
    initial, types = unpack_operands("scf.for init", iter_args)
    arguments, lines, _ = nested_region(builder, _yielding(body, types, always=False), argument_types=[induction_type or index, *types])
    iv, carried = arguments[0], arguments[1:]
    head = "scf.for" + (" unsigned" if unsigned else "") + f" {iv} = {lower} to {upper} step {step}"
    if initial:
        head += f" iter_args({', '.join(f'{a} = {v}' for a, v in zip(carried, initial, strict=True))}) -> ({', '.join(types)})"
    if induction_type:
        head += f" : {induction_type}"
    names = builder.create(head, results=len(types), region=lines)
    return typed_results(names, types)


def _bound_list(values):
    return f"({', '.join(str(v) for v in values)})"


def forall(builder, upper_bounds, body, lower_bounds=None, steps=None, shared_outs=(), mapping=None):
    """scf.forall over the bounds (ints and index SSA names); body(region_builder, *ivs, *shared out arguments) emits the
    iteration, ending with forall_in_parallel when there are shared_outs ((tensor ssa, type) pairs). mapping: the attribute
    texts of the loop dims' mapping ([#gpu.block<x>]). Returns the updated shared outputs."""
    rank = len(upper_bounds)
    lower_bounds = [0] * rank if lower_bounds is None else lower_bounds
    steps = [1] * rank if steps is None else steps
    if len(lower_bounds) != rank or len(steps) != rank:
        raise ValueError("scf.forall bounds and steps must have equal rank")
    initial, types = unpack_operands("scf.forall shared_outs", shared_outs)

    def forall_body(region, *args):
        region._scf_terminator = "scf.forall.in_parallel"
        values = body(region, *args)
        if hasattr(region, "_parallel_end") and region._parallel_end != len(region.lines):
            raise ValueError("scf.forall.in_parallel must be the final operation")
        return values

    arguments, lines, returned = nested_region(builder, forall_body, argument_types=[index] * rank + types)
    check_operands("scf.forall", returned, ())
    ivs, outs = arguments[:rank], arguments[rank:]
    if all(v == 0 for v in lower_bounds) and all(v == 1 for v in steps):
        bounds = f"in {_bound_list(upper_bounds)}"
    else:
        bounds = f"= {_bound_list(lower_bounds)} to {_bound_list(upper_bounds)} step {_bound_list(steps)}"
    head = f"scf.forall ({', '.join(ivs)}) {bounds}"
    if initial:
        head += (f" shared_outs({', '.join(f'{a} = {v}' for a, v in zip(outs, initial, strict=True))}) -> "
                 f"({', '.join(types)})")
    trailer = f" {{mapping = [{', '.join(mapping)}]}}" if mapping else ""
    names = builder.create(head, results=len(types), region=lines, trailer=trailer)
    return typed_results(names, types)


def forall_in_parallel(builder, body):
    """scf.forall.in_parallel: the terminator of scf.forall; body(region_builder) emits the tensor.parallel_insert_slice ops."""
    block = _require_terminator(builder, "scf.forall.in_parallel")
    if hasattr(block, "_parallel_end"):
        raise ValueError("duplicate scf.forall.in_parallel")
    _, lines, returned = nested_region(builder, lambda r: _implicit_terminator(r, body))
    check_operands("scf.forall.in_parallel", returned, ())
    result = builder.create("scf.forall.in_parallel", results=0, region=lines)
    if hasattr(block, "_scf_terminator"):
        block._parallel_end = len(block.lines)
    return result


def parallel(builder, lower_bounds, upper_bounds, steps, body, init_values=(), reductions=(), unsigned=False):
    """scf.parallel; body(region_builder, *ivs) returns one value per init value, reduced into it by the matching reductions
    callback (see reduce). init_values: (ssa, type) pairs. Returns the reduced values."""
    if not len(lower_bounds) == len(upper_bounds) == len(steps):
        raise ValueError("scf.parallel bounds and steps must have equal rank")
    initial, types = unpack_operands("scf.parallel init", init_values)
    if len(reductions) != len(initial):
        raise ValueError("scf.parallel needs one reduction per initial value")

    def region_body(region, *ivs):
        values = _implicit_terminator(region, body, *ivs)
        reduce(region, region_operands("scf.reduce", values, types), reductions)
    ivs, lines, _ = nested_region(builder, region_body, argument_types=[index] * len(lower_bounds))
    head = ("scf.parallel" + (" unsigned" if unsigned else "") + f" ({', '.join(ivs)}) = ({', '.join(lower_bounds)}) to "
            f"({', '.join(upper_bounds)}) step ({', '.join(steps)})")
    if initial:
        head += f" init ({', '.join(initial)})"
    names = builder.create(head + _arrow_types(types), results=len(types), region=lines)
    return typed_results(names, types)


def while_(builder, inits, before, after, result_types):
    """scf.while: before(region_builder, *values) returns (condition, *forwarded) — the loop ends unless condition, with the
    forwarded values (of result_types) as results; after(region_builder, *forwarded) returns the next values (of the inits'
    types). inits: (ssa, type) pairs."""
    initial, init_types = unpack_operands("scf.while init", inits)

    def before_body(region, *values):
        returned = _implicit_terminator(region, before, *values)
        predicate, *forwarded = region_operands("scf.condition", returned, [int1, *result_types])
        condition(region, predicate[0], forwarded)
    with region_group(builder) as build:
        before_arguments, before_lines, _ = build(before_body, argument_types=init_types)
        after_arguments, after_lines, _ = build(_yielding(after, init_types, always=True), argument_types=result_types)
    if after_arguments:
        after_lines.insert(0, asm.block_header(after_arguments, result_types))
    shown = f" ({', '.join(f'{a} = {v}' for a, v in zip(before_arguments, initial, strict=True))})" if initial else ""
    names = builder.create(f"scf.while{shown} : {asm.functional_type(init_types, result_types)}", results=len(result_types),
                           region=before_lines, other_regions=[(" do ", after_lines)])
    return typed_results(names, result_types)


# --- conditionals and regions --------------------------------------------------------------------------------------

def if_(builder, condition_value, then_body, else_body=None, result_types=()):
    """scf.if; then_body / else_body (region_builder) return the values of result_types (the builder writes scf.yield)."""
    if result_types and else_body is None:
        raise ValueError("scf.if with results requires an else branch")
    always = bool(result_types)
    with region_group(builder) as build:
        _, then_lines, _ = build(_yielding(then_body, result_types, always))
        other = []
        if else_body is not None:
            _, else_lines, _ = build(_yielding(else_body, result_types, always))
            other = [(" else ", else_lines)]
    shown = f" -> ({', '.join(result_types)})" if result_types else ""
    names = builder.create(f"scf.if {condition_value}{shown}", results=len(result_types), region=then_lines, other_regions=other)
    return typed_results(names, result_types)


def index_switch(builder, arg, cases, case_bodies, default_body, result_types=()):
    """scf.index_switch on the index `arg`: case_bodies[k] runs when arg == cases[k], default_body otherwise; each returns the
    values of result_types. The printer shows each case's scf.yield, and the default region's only when it yields values."""
    if len(cases) != len(case_bodies):
        raise ValueError("scf.index_switch requires one body per case")
    with region_group(builder) as build:
        regions = [build(_yielding(b, result_types, always=True))[1] for b in case_bodies]
        regions.append(build(_yielding(default_body, result_types, always=bool(result_types)))[1])
    labels = [f"case {c}" for c in cases] + ["default"]
    head = f"scf.index_switch {arg}" + (f" -> {', '.join(result_types)}" if result_types else "") + f" {labels[0]}"
    names = builder.create(head, results=len(result_types), region=regions[0],
                          other_regions=[(f" {label} ", lines) for label, lines in zip(labels[1:], regions[1:], strict=True)])
    return typed_results(names, result_types)


def execute_region(builder, body, result_types=(), no_inline=False):
    """scf.execute_region: body(region_builder) returns the values of result_types."""
    _, lines, _ = nested_region(builder, _yielding(body, result_types, always=True))
    flag = " no_inline" if no_inline else ""
    names = builder.create(f"scf.execute_region{_arrow_types(result_types)}{flag}", results=len(result_types), region=lines)
    return typed_results(names, result_types)


@dataclass
class _Frame:
    parent: list
    names: tuple
    types: tuple
    head: str
    then_lines: list | None = None
    yield_end: int | None = None


class RegionBuilder(OpBuilder):
    """Compatibility interface for incremental control flow. Prefer for_ and if_ callbacks."""

    def __init__(self):
        super().__init__()
        self.frames = []

    def bind(self, *names):
        return NamedResults(self, names)

    def _begin(self, names, types, head, arguments=()):
        parent = self._enter_region((*names, *arguments))
        self.frames.append(_Frame(parent, names, types, head))

    def begin_if(self, condition, names=(), types=()):
        names, types = tuple(names), tuple(types)
        if len(names) != len(types):
            raise ValueError("conditional result arity mismatch")
        self._begin(names, types, f"scf.if {condition}{_arrow_types(types)}")

    def begin_for(self, result, iv, lower, upper, step, arg, initial, ty):
        head = f"scf.for {iv} = {lower} to {upper} step {step} iter_args({arg} = {initial}) -> ({ty})"
        self._begin((result,), (ty,), head, (iv, arg))

    def _restore(self):
        frame = self.frames.pop()
        self._leave_region(frame.parent)
        return frame

    def _emit_yield(self, builder, values):
        frame = self.frames[-1]
        try:
            if frame.yield_end is not None:
                raise ValueError("duplicate scf.yield")
            result = _checked_yield(builder, values, frame.types)
        except (TypeError, ValueError):
            self._restore()
            raise
        frame.yield_end = len(self.lines)
        return result

    def _check_branch(self):
        frame = self.frames[-1]
        if frame.yield_end is None and frame.types:
            self._restore()
            raise ValueError(f"missing scf.yield for {frame.types}")
        if frame.yield_end is not None and frame.yield_end != len(self.lines):
            self._restore()
            raise ValueError("scf.yield must be the final operation in its block")
        return frame

    def otherwise(self):
        if not self.frames:
            raise ValueError("expected an open then region")
        frame = self._check_branch()
        if frame.then_lines is not None or not frame.head.startswith("scf.if "):
            self._restore()
            raise ValueError("expected an open then region")
        frame.then_lines = self.lines
        frame.yield_end = None
        self._leave_region(frame.parent)
        self._enter_region(frame.names)

    def end(self):
        if not self.frames:
            raise ValueError("expected an open region")
        self._check_branch()
        last = self.lines
        frame = self._restore()
        if frame.head.startswith("scf.if ") and frame.types and frame.then_lines is None:
            raise ValueError("scf.if with results requires an else branch")
        other = () if frame.then_lines is None else ((" else ", last),)
        first = last if frame.then_lines is None else frame.then_lines
        self.bind(*frame.names).create(frame.head, len(frame.names), region=first, other_regions=other)
