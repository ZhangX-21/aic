"""Throughput and latency of arithmetic / SFU / tensor-core PTX instructions.

Method: one 1024-thread block per SM executes a long unrolled loop of the
instruction under test on CH independent register chains (throughput), or one
warp executes a single dependent chain (latency). Cycles come from clock64
inside the kernel, so the result does not depend on the SM clock.
"""

import statistics

import torch

from common.gpu_ptx import PTX_HEADER, Module, f32_bits, sass_histogram

# name, fmt, kind (u=unary, b=binary, t=ternary), reg type, ops per element
# {d} destination, {a}/{b} sources, {c} runtime constant. kind decides which exist.
F32, B32, F64, S64 = "f32", "b32", "f64", "s64"
ALU = [
    ("add.f32", "add.f32 {d}, {a}, {b};", "b", F32, 1),
    ("mul.f32", "mul.f32 {d}, {a}, {b};", "b", F32, 1),
    ("fma.rn.f32", "fma.rn.f32 {d}, {a}, {b}, {c};", "t", F32, 1),
    ("max.f32", "max.f32 {d}, {a}, {b};", "b", F32, 1),
    ("fma.rn.f16x2", "fma.rn.f16x2 {d}, {a}, {b}, {c};", "t", B32, 1),
    ("fma.rn.bf16x2", "fma.rn.bf16x2 {d}, {a}, {b}, {c};", "t", B32, 1),
    ("fma.rn.f64", "fma.rn.f64 {d}, {a}, {b}, {c};", "t", F64, 1),
    ("add.f64", "add.f64 {d}, {a}, {b};", "b", F64, 1),
    ("rcp.approx.ftz.f32 (+fma)", "rcp.approx.ftz.f32 {d}, {a}; fma.rn.f32 {d}, {d}, {b}, {c};", "t", F32, 1),
    ("rsqrt.approx.ftz.f32", "rsqrt.approx.ftz.f32 {d}, {a};", "u", F32, 1),
    ("sqrt.approx.ftz.f32", "sqrt.approx.ftz.f32 {d}, {a};", "u", F32, 1),
    ("ex2.approx.ftz.f32", "ex2.approx.ftz.f32 {d}, {a};", "u", F32, 1),
    ("lg2.approx.ftz.f32", "lg2.approx.ftz.f32 {d}, {a};", "u", F32, 1),
    ("sin.approx.ftz.f32", "sin.approx.ftz.f32 {d}, {a};", "u", F32, 1),
    ("tanh.approx.f32", "tanh.approx.f32 {d}, {a};", "u", F32, 1),
    ("div.rn.f32", "div.rn.f32 {d}, {a}, {c};", "u", F32, 1),
    ("div.full.f32", "div.full.f32 {d}, {a}, {b};", "b", F32, 1),
    ("sqrt.rn.f32", "sqrt.rn.f32 {d}, {a};", "u", F32, 1),
    ("add.s32", "add.s32 {d}, {a}, {b};", "b", B32, 1),
    ("mad.lo.s32", "mad.lo.s32 {d}, {a}, {b}, {c};", "t", B32, 1),
    ("mul.lo.s32", "mul.lo.s32 {d}, {a}, {b};", "b", B32, 1),
    ("mul.hi.s32", "mul.hi.s32 {d}, {a}, {b};", "b", B32, 1),
    ("mul24.lo.s32", "mul24.lo.s32 {d}, {a}, {b};", "b", B32, 1),
    ("shl.b32", "shl.b32 {d}, {a}, {b};", "b", B32, 1),
    ("and.b32", "and.b32 {d}, {a}, {b};", "b", B32, 1),
    ("xor.b32", "xor.b32 {d}, {a}, {b};", "b", B32, 1),
    ("lop3.b32", "lop3.b32 {d}, {a}, {b}, {c}, 0xca;", "t", B32, 1),
    ("min.s32", "min.s32 {d}, {a}, {b};", "b", B32, 1),
    ("prmt.b32", "prmt.b32 {d}, {a}, {b}, {c};", "t", B32, 1),
    ("popc.b32", "popc.b32 {d}, {a};", "u", B32, 1),
    ("clz.b32", "clz.b32 {d}, {a};", "u", B32, 1),
    ("brev.b32", "brev.b32 {d}, {a};", "u", B32, 1),
    ("add.s64", "add.s64 {d}, {a}, {b};", "b", S64, 1),
    ("shfl.sync.bfly.b32", "shfl.sync.bfly.b32 {d}, {a}, 1, 0x1f, 0xffffffff;", "u", B32, 1),
]

# name, mma suffix, A regs, B regs, C/D regs, accumulator type, flops per mma
MMA = [
    ("mma.m16n8k8.tf32", "m16n8k8.row.col.f32.tf32.tf32.f32", 4, 2, 4, "f32", 2 * 16 * 8 * 8),
    ("mma.m16n8k4.tf32", "m16n8k4.row.col.f32.tf32.tf32.f32", 2, 1, 4, "f32", 2 * 16 * 8 * 4),
    ("mma.m16n8k16.f16", "m16n8k16.row.col.f32.f16.f16.f32", 4, 2, 4, "f32", 2 * 16 * 8 * 16),
    ("mma.m16n8k8.f16", "m16n8k8.row.col.f32.f16.f16.f32", 2, 1, 4, "f32", 2 * 16 * 8 * 8),
    ("mma.m16n8k16.bf16", "m16n8k16.row.col.f32.bf16.bf16.f32", 4, 2, 4, "f32", 2 * 16 * 8 * 16),
    ("mma.m16n8k32.s8", "m16n8k32.row.col.s32.s8.s8.s32", 4, 2, 4, "s32", 2 * 16 * 8 * 32),
    ("mma.m8n8k4.f64", "m8n8k4.row.col.f64.f64.f64.f64", 1, 1, 2, "f64", 2 * 8 * 8 * 4),
]

_SEEDS = {F32: (f32_bits(0.75), f32_bits(1.0001)), B32: (0x9E3779B9, 0x85EBCA6B),
          F64: (0x3FE80000, 0x3F50624D), S64: (0x9E3779B9, 0x85EBCA6B)}
_RT = {F32: ".f32", B32: ".b32", F64: ".f64", S64: ".s64"}
_NREGBITS = {F32: 32, B32: 32, F64: 64, S64: 64}


def _prologue(name, regdecl):
    return (f".visible .entry {name}(.param .u64 pout, .param .u32 piters, "
            ".param .u32 ps0, .param .u32 ps1)\n.maxntid 1024, 1, 1\n{\n"
            "  .reg .u32 %rtid, %rbid, %it, %s0, %s1, %t0, %t1, %acc, %rsmid;\n"
            "  .reg .u64 %po, %ck0, %ck1, %off;\n  .reg .pred %p;\n" + regdecl +
            "  ld.param.u64 %po, [pout];\n  ld.param.u32 %it, [piters];\n"
            "  ld.param.u32 %s0, [ps0];\n  ld.param.u32 %s1, [ps1];\n"
            "  mov.u32 %rtid, %tid.x;\n  mov.u32 %rbid, %ctaid.x;\n  mov.u32 %rsmid, %smid;\n")


def _epilogue(sink_expr):
    return (f"  mov.u32 %acc, {sink_expr};\n"
            "  bar.sync 0;\n  mov.u64 %ck1, %clock64;\n"
            "  mov.u32 %t0, %ntid.x;\n  mad.lo.u32 %t0, %rbid, %t0, %rtid;\n"
            "  mul.wide.u32 %off, %t0, 4;\n  add.u64 %off, %off, %po;\n"
            "  add.u64 %off, %off, 16384;\n  st.global.u32 [%off], %acc;\n"
            "  setp.ne.u32 %p, %rtid, 0;\n  @%p bra DONE;\n"
            "  sub.u64 %ck1, %ck1, %ck0;\n  mul.wide.u32 %off, %rbid, 8;\n"
            "  add.u64 %off, %off, %po;\n  st.global.u64 [%off], %ck1;\n"
            "  mul.wide.u32 %off, %rbid, 4;\n  add.u64 %off, %off, %po;\n"
            "  add.u64 %off, %off, 8192;\n  st.global.u32 [%off], %rsmid;\n"
            "DONE:\n  ret;\n}\n")


def gen_alu(entry, ch, unroll):
    name, fmt, kind, t, nops = entry
    rt = _RT[t]
    regs = f"  .reg {rt} %a<{ch}>, %b<{ch}>, %cst;\n  .reg .b32 %u;\n"
    s = _prologue("bench", regs)
    s0, s1 = _SEEDS[t]
    for k in range(ch):
        for r in "ab":
            s += f"  add.u32 %t0, %s0, %rtid;\n  add.u32 %t0, %t0, {k};\n"
            if _NREGBITS[t] == 32:
                s += f"  mov.b32 %{r}{k}, %t0;\n"
            else:
                s += f"  add.u32 %t1, %s1, {k};\n  mov.b64 %{r}{k}, {{%t0, %t1}};\n"
    if _NREGBITS[t] == 32:
        s += "  mov.b32 %cst, %s1;\n"
    else:
        s += "  mov.b64 %cst, {%s1, %s0};\n"
    s += "  bar.sync 0;\n  mov.u64 %ck0, %clock64;\nLOOP:\n"
    for r in range(unroll):
        src, dst = ("a", "b") if r % 2 == 0 else ("b", "a")
        for k in range(ch):
            s += "  " + fmt.format(d=f"%{dst}{k}", a=f"%{src}{k}",
                                   b=f"%{src}{(k - 1) % ch}", c="%cst") + "\n"
    s += "  sub.u32 %it, %it, 1;\n  setp.ne.u32 %p, %it, 0;\n  @%p bra LOOP;\n"
    if _NREGBITS[t] == 32:
        s += "".join(f"  mov.b32 %u, %a{k};\n  xor.b32 %t0, %t0, %u;\n" for k in range(ch))
    else:
        s += "".join(f"  mov.b64 {{%u, %t1}}, %a{k};\n  xor.b32 %t0, %t0, %u;\n  xor.b32 %t0, %t0, %t1;\n"
                     for k in range(ch))  # keep both halves live (no dead-code trimming)
    return PTX_HEADER + s + _epilogue("%t0")


def gen_mma(entry, ch, unroll):
    name, suffix, na, nb, nc, acc, _ = entry
    at = ".f64" if acc == "f64" else ".b32"
    ct = {"f32": ".f32", "s32": ".s32", "f64": ".f64"}[acc]
    regs = (f"  .reg {at} %ra<{na}>, %rb<{nb}>;\n  .reg {ct} %c<{ch * nc}>;\n  .reg .b32 %u;\n")
    s = _prologue("bench", regs)
    for i in range(na):
        s += (f"  add.u32 %t0, %s0, %rtid;\n  add.u32 %t1, %s1, {i};\n"
              + (f"  mov.b64 %ra{i}, {{%t0, %t1}};\n" if acc == "f64" else f"  mov.b32 %ra{i}, %t0;\n"))
    for i in range(nb):
        s += (f"  add.u32 %t0, %s1, %rtid;\n  add.u32 %t1, %s0, {i};\n"
              + (f"  mov.b64 %rb{i}, {{%t0, %t1}};\n" if acc == "f64" else f"  mov.b32 %rb{i}, %t0;\n"))
    for i in range(ch * nc):
        s += (f"  add.u32 %t0, %s0, {i};\n"
              + (f"  mov.b32 %c{i}, %t0;\n" if acc != "f64" else f"  mov.b64 %c{i}, {{%t0, %s1}};\n"))
    s += "  bar.sync 0;\n  mov.u64 %ck0, %clock64;\nLOOP:\n"
    for _ in range(unroll):
        for k in range(ch):
            cs = ", ".join(f"%c{k * nc + j}" for j in range(nc))
            a = ", ".join(f"%ra{j}" for j in range(na))
            b = ", ".join(f"%rb{j}" for j in range(nb))
            s += f"  mma.sync.aligned.{suffix} {{{cs}}}, {{{a}}}, {{{b}}}, {{{cs}}};\n"
    s += "  sub.u32 %it, %it, 1;\n  setp.ne.u32 %p, %it, 0;\n  @%p bra LOOP;\n"
    conv = "mov.b32 %u, %c{i};" if acc != "f64" else "mov.b64 {{%u, %t1}}, %c{i};"
    fold = "\n  xor.b32 %t0, %t0, %u;\n"
    if acc == "f64":
        fold += "  xor.b32 %t0, %t0, %t1;\n"
    s += "".join("  " + conv.format(i=i) + fold for i in range(ch * nc))
    return PTX_HEADER + s + _epilogue("%t0")


def launch_timing(ptx, warps, nblocks, iters, s0, s1):
    mod = Module(ptx)
    dyn = 120 * 1024 if nblocks > 1 else 0   # forces one 1024-thread block per SM
    fn = mod.function("bench", dyn)
    out = torch.zeros(1 << 18, dtype=torch.int64, device="cuda")
    mod.launch(fn, (nblocks, 1, 1), (32 * warps, 1, 1), [out, iters, s0, s1], dyn)
    torch.cuda.synchronize()
    el = out[:nblocks].cpu().tolist()
    sm = out.view(torch.int32)[2048:2048 + nblocks].cpu().tolist()
    return el, sm


def measure(entry, is_mma=False, ch=8, unroll=16, iters=200, warps=32):
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    gen = gen_mma if is_mma else gen_alu
    s0, s1 = (_SEEDS[F32] if not is_mma else (f32_bits(0.5), f32_bits(0.25)))
    if not is_mma:
        s0, s1 = _SEEDS[entry[3]]
    ptx = gen(entry, ch, unroll)
    hist = sass_histogram(ptx)
    el, sm = launch_timing(ptx, warps, nsm, iters, s0, s1)
    thr_cycles = statistics.median(el)
    ops = ch * unroll * iters
    warp_instr_clk = warps * ops / thr_cycles
    ptx1 = gen(entry, 1, unroll)
    el1, _ = launch_timing(ptx1, 1, 1, iters, s0, s1)
    lat = el1[0] / (unroll * iters)
    return {
        "name": entry[0], "warp_instr_per_clk_sm": warp_instr_clk,
        "thread_ops_per_clk_sm": 32 * warp_instr_clk,
        "cycles_per_warp_instr_per_subpartition": 4 / warp_instr_clk,
        "latency_cycles": lat if lat >= 1.0 else None,  # <1: ptxas folded the 1-chain
        "sms_distinct": len(set(sm)), "sass_top": hist.most_common(4),
        "sass_per_ptx": {o: round(n / (ch * unroll), 2) for o, n in hist.most_common(6)
                         if n / (ch * unroll) >= 0.2},
    }
