"""Check the imported result ABI before binding a single collective kernel."""
from aic.core.dtypes import bfloat16, int32
from aic.targets.nvgpu.linalg import read_linalg
from aic.importer.collective import import_oneshot, import_push
from aic.problems.mhc.ar import HIDDEN
from aic.core.errors import PolyUnsupported


def check_peer_addresses(world, slot_bytes, addresses):
    """Targets point at the sender's slot in each disjoint, double-buffered allocation."""
    if (len(addresses) != world + 1
            or any(type(p) is not int or p <= 0 or p % 16 for p in addresses)):
        raise ValueError("expected aligned peer addresses and one aligned local base")
    *targets, local = addresses
    span = 2 * world * slot_bytes
    for rank, target in enumerate(targets):
        if target != local + rank * slot_bytes:
            continue
        bases = sorted(p - rank * slot_bytes for p in targets)
        if (bases[0] > 0 and bases[-1] + span <= 2**64
                and all(b - a >= span for a, b in zip(bases, bases[1:]))):
            return
    raise ValueError("peer addresses must cover distinct buffers including the local rank")


def _result(text, kind, shape):
    program = read_linalg(text)
    if len(program.groups) != 1:
        raise PolyUnsupported("incomplete collective")
    group = program.groups[0]
    if (group.kind != kind + "_result" or group.origin != kind or len(group.outputs) != 1
            or group.stmts != tuple(program.stmts) or program.copies
            or group.outputs[0] is not program.stmts[-1].out.array or group.outputs[0].shape != shape):
        raise PolyUnsupported("collective result layout")
    return group


def check_push(problem, *, broadcast):
    text = import_push(problem, broadcast=broadcast)
    kind = "broadcast" if broadcast else "gather"
    world, elements = problem.world, problem.elements
    shape = [world, elements] if broadcast else [world, world, elements]
    group = _result(text, kind, shape)
    if len(group.stmts) != 1 or len(group.stmts[0].ins) != 1:
        raise PolyUnsupported("invalid push payload")
    copy = group.stmts[0]
    dtype = int32 if broadcast else bfloat16
    if (copy.ins[0].array.dtype != dtype or group.outputs[0].dtype != dtype
            or copy.ins[0].dims != list(range(1, len(shape))) or copy.out.dims != list(range(len(shape)))
            or broadcast and group.attr("source") != "0"):
        raise PolyUnsupported("collective payload or source order")


def check_oneshot(problem):
    shape = [problem.world, problem.rows, problem.width]
    group = _result(import_oneshot(problem), "oneshot", shape)
    if group.outputs[0].dtype != bfloat16 or group.stmts[-1].ins[0].dims != [1, 2]:
        raise PolyUnsupported("invalid OneShot distribution")


def peer_ranges(tokens, slot_bytes, rank, counters, peers):
    """Disjoint double-buffer mappings in this process, or None on invalid geometry."""
    if (type(tokens) is not int or tokens <= 0 or type(counters) is not int
            or type(slot_bytes) is not int or slot_bytes < tokens * HIDDEN * 2 or slot_bytes % 16
            or type(rank) is not int or not 0 <= rank < len(peers) or not 0 < counters < 2**31):
        return None
    ranges = []
    for start in peers:
        if type(start) is not int:
            return None
        end = start + 2 * len(peers) * slot_bytes
        if start <= 0 or start % 16 or end >= 1 << 63 or any(start < hi and lo < end for lo, hi in ranges):
            return None
        ranges.append((start, end))
    return ranges
