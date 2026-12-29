"""Which instructions share an execution pipe?

For two instruction types A and B run T_A and T_B (separately) and T_AB (both,
interleaved, same instruction counts). If they use different pipes the
dual-issue scheduler overlaps them and T_AB ~ max(T_A, T_B); if they share a
pipe T_AB ~ T_A + T_B.
"""

import statistics

import torch

from alu import alu_bench as ab
from common.gpu_ptx import PTX_HEADER, Module


def _decl_init(pfx, entry, ch):
    name, fmt, kind, t, _ = entry
    rt = ab._RT[t]
    wide = ab._NREGBITS[t] == 64
    decl = f"  .reg {rt} %{pfx}a<{ch}>, %{pfx}b<{ch}>, %{pfx}cst;\n"
    init = ""
    for k in range(ch):
        for r in "ab":
            init += f"  add.u32 %t0, %s0, %rtid;\n  add.u32 %t0, %t0, {k};\n"
            init += (f"  add.u32 %t1, %s1, {k};\n  mov.b64 %{pfx}{r}{k}, {{%t0, %t1}};\n"
                     if wide else f"  mov.b32 %{pfx}{r}{k}, %t0;\n")
    init += (f"  mov.b64 %{pfx}cst, {{%s1, %s0}};\n" if wide else f"  mov.b32 %{pfx}cst, %s1;\n")
    return decl, init


def _round(pfx, entry, ch, r):
    _, fmt, _, _, _ = entry
    src, dst = ("a", "b") if r % 2 == 0 else ("b", "a")
    return "".join("  " + fmt.format(d=f"%{pfx}{dst}{k}", a=f"%{pfx}{src}{k}",
                                      b=f"%{pfx}{src}{(k - 1) % ch}", c=f"%{pfx}cst") + "\n"
                   for k in range(ch))


def gen_pair(ea, eb, ch=4, unroll=16):
    entries = [("p", ea)] + ([("q", eb)] if eb else [])
    decl = "  .reg .b32 %u;\n" + "".join(_decl_init(p, e, ch)[0] for p, e in entries)
    s = ab._prologue("bench", decl)
    s += "".join(_decl_init(p, e, ch)[1] for p, e in entries)
    s += "  bar.sync 0;\n  mov.u64 %ck0, %clock64;\nLOOP:\n"
    for r in range(unroll):
        s += "".join(_round(p, e, ch, r) for p, e in entries)
    s += "  sub.u32 %it, %it, 1;\n  setp.ne.u32 %p, %it, 0;\n  @%p bra LOOP;\n"
    s += "  mov.u32 %t0, 0;\n"
    for p, e in entries:
        for k in range(ch):
            reg = f"%{p}a{k}"
            wide = ab._NREGBITS[e[3]] == 64
            s += (f"  mov.b64 {{%u, %t1}}, {reg};\n" if wide else f"  mov.b32 %u, {reg};\n")
            s += "  xor.b32 %t0, %t0, %u;\n" + ("  xor.b32 %t0, %t0, %t1;\n" if wide else "")
    return PTX_HEADER + s + ab._epilogue("%t0")


def _time(ea, eb, iters=100):
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    el, _ = ab.launch_timing(gen_pair(ea, eb), 32, nsm, iters, *ab._SEEDS["f32"])
    return statistics.median(el)


def overlap(name_a, name_b, iters=100):
    by = {e[0]: e for e in ab.ALU}
    ea, eb = by[name_a], by[name_b]
    ta, tb, tab = _time(ea, None, iters), _time(eb, None, iters), _time(ea, eb, iters)
    # If one stream is much shorter, the two timing hypotheses almost coincide.
    if min(ta, tb) < 0.25 * max(ta, tb):
        verdict = "inconclusive (imbalanced)"
    elif tab < 1.25 * max(ta, tb) and tab <= 0.85 * (ta + tb):
        verdict = "overlap likely"
    elif tab > 0.85 * (ta + tb) and tab >= 1.25 * max(ta, tb):
        verdict = "serialization likely"
    else:
        verdict = "partial or inconclusive"
    return {"A": name_a, "B": name_b, "T_A": ta, "T_B": tb, "T_AB": tab,
            "ratio_to_max": tab / max(ta, tb), "ratio_to_sum": tab / (ta + tb),
            "verdict": verdict}


PAIRS = [
    ("fma.rn.f32", "mad.lo.s32"), ("fma.rn.f32", "lop3.b32"), ("fma.rn.f32", "shl.b32"),
    ("lop3.b32", "shl.b32"), ("lop3.b32", "mad.lo.s32"), ("fma.rn.f32", "rsqrt.approx.ftz.f32"),
    ("lop3.b32", "popc.b32"), ("rsqrt.approx.ftz.f32", "popc.b32"),
    ("fma.rn.f32", "fma.rn.f16x2"), ("fma.rn.f32", "fma.rn.f64"),
]
