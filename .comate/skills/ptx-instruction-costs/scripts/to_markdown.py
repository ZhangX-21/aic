"""Render measured.json as the markdown reference tables.

Usage: python to_markdown.py input.json > report.md
"""

import json
import sys

# SASS opcode -> pipe label. "verified" entries were confirmed with pipes_bench.py
# (overlap / serialization experiments); the rest are inferred from the measured rate.
PIPE = {
    "FFMA": "FMA", "FADD": "FMA", "FMUL": "FMA", "IMAD": "FMA (verified: shares with FFMA)",
    "HFMA2": "FMA/FP16 (partial overlap with FFMA)", "DFMA": "FP64", "DADD": "FP64",
    "DMMA": "Tensor (FP64)", "HMMA": "Tensor", "IMMA": "Tensor",
    "IADD3": "ALU", "LOP3": "ALU (verified: shares with SHF)", "SHF": "ALU", "PRMT": "ALU",
    "IMNMX": "ALU", "FMNMX": "ALU", "SGXT": "ALU", "FSEL": "ALU", "FSETP": "ALU", "ISETP": "ALU",
    "MUFU": "XU (verified: shares with POPC)", "POPC": "XU", "FLO": "XU", "BREV": "XU",
    "SHFL": "LSU/shuffle", "LDS": "LSU", "LDG": "LSU", "MOV": "ALU/FMA",
    "BRA": "branch", "BSSY": "branch", "BSYNC": "branch",
}
MACS = {"mma.m16n8k8.tf32": "16x8x8", "mma.m16n8k4.tf32": "16x8x4", "mma.m16n8k16.f16": "16x8x16",
        "mma.m16n8k8.f16": "16x8x8", "mma.m16n8k16.bf16": "16x8x16", "mma.m16n8k32.s8": "16x8x32",
        "mma.m8n8k4.f64": "8x8x4"}
NOTES = {
    "div.rn.f32": "software sequence with a rare slow path; inf/NaN/denormal operands cost far more",
    "sqrt.rn.f32": "software sequence (Newton refinement + slow-path branch)",
    "mul24.lo.s32": "no native mul24 on sm_80: IMAD + SGXT",
    "add.s32": "ptxas splits adds between IMAD (FMA pipe) and IADD3 (ALU pipe)",
    "add.s64": "two 32-bit adds with carry",
    "and.b32": "ptxas fuses two logic ops into one LOP3; SASS rate is half the PTX rate",
    "xor.b32": "ptxas fuses two logic ops into one LOP3; SASS rate is half the PTX rate",
    "rcp.approx.ftz.f32 (+fma)": "paired with an FFMA to stop ptxas folding rcp(rcp(x)); MUFU-bound",
    "sin.approx.ftz.f32": "FMUL range reduction + MUFU.SIN",
    "clz.b32": "FLO + IADD3", "fma.rn.bf16x2": "half the f16x2 rate on GA100",
}


PIPE_BY_NAME = {
    "sin.approx.ftz.f32": "XU (MUFU.SIN) + FMA (FMUL range reduction)",
    "div.rn.f32": "FMA (FFMA chain) + XU (MUFU.RCP) + branch",
    "div.full.f32": "FMA + ALU + XU (MUFU.RCP)",
    "sqrt.rn.f32": "FMA + ALU + branch",
    "clz.b32": "XU (FLO) + ALU (IADD3)",
    "add.s32": "FMA (IMAD.IADD) + ALU (IADD3), split by ptxas",
    "add.s64": "FMA (IMAD) + ALU (IADD3), two instructions",
    "mul24.lo.s32": "FMA (IMAD) + ALU (SGXT)",
}


def sass(row):
    return " + ".join(f"{n} x{v:g}" for n, v in row.get("sass_per_ptx", {}).items()
                      if n not in ("NOP", "CS2R", "UIADD3", "UMOV", "MOV") and
                      (n not in ("IADD3", "IMAD") or row["name"].startswith(("add", "mad", "mul"))))


def pipe(row):
    if row["name"] in PIPE_BY_NAME:
        return PIPE_BY_NAME[row["name"]]
    for n in row.get("sass_per_ptx", {}):
        if n in PIPE and n not in ("MOV",):
            return PIPE[n]
    return "?"


def fmt(x, nd=2):
    return "n/a" if x is None else f"{x:.{nd}f}"


def main(path):
    with open(path) as source:
        r = json.load(source)
    a100 = r["cc"] == "8.0" and "A100" in r["device"]
    p = print
    p(f"# Measured instruction costs: {r['device']} (compute capability {r['cc']})\n")
    p(f"{r['sms']} SMs, SM clock about {r['sm_clock_hz'] / 1e6:.0f} MHz under this load "
      "(estimated from cycle counter vs wall time). "
      "All cycle numbers are SM clock cycles and do not depend on the clock estimate.\n")
    p("The SASS histogram is from offline assembly. Check the actual device binary when interpreting the results.\n")
    p("## Arithmetic, special-function and conversion instructions\n")
    p("`ops/clk/SM` is thread-level operations per clock per SM (what NVIDIA's throughput table lists). "
      "`cyc/warp-instr/SM` is the SM-wide issue interval for one warp instruction when all four "
      "sub-partitions are busy; `cyc/warp-instr/sub-partition` is the same for one scheduler "
      "(4x larger). `latency` is the dependent-issue latency from a single-warp chain.\n")
    p("| PTX | SASS per PTX op | pipe | ops/clk/SM | cyc/warp-instr/SM | cyc/warp-instr/sub-partition | latency | note |")
    p("|---|---|---|---|---|---|---|---|")
    for x in r["alu"]:
        if x["name"].startswith("mma"):
            continue
        w = x["warp_instr_per_clk_sm"]
        p(f"| `{x['name']}` | {sass(x)} | {pipe(x) if a100 else 'unverified'} | {x['thread_ops_per_clk_sm']:.1f} | "
          f"{1 / w:.3f} | {fmt(x['cycles_per_warp_instr_per_subpartition'])} | "
          f"{fmt(x['latency_cycles'], 1)} | {NOTES.get(x['name'], '') if a100 else ''} |")
    p("\n## Tensor-core `mma.sync`\n")
    p("One warp instruction multiplies an MxK by a KxN tile. `FLOPs/clk/SM` counts 2 FLOPs per multiply-add. "
      "Cycles per MMA are for one warp instruction.\n")
    p("| PTX | tile MxNxK | SASS | MMAs/clk/SM | cyc/mma/SM | cyc/mma/sub-partition | FLOPs/clk/SM | latency |")
    p("|---|---|---|---|---|---|---|---|")
    for x in r["alu"]:
        if not x["name"].startswith("mma"):
            continue
        w = x["warp_instr_per_clk_sm"]
        p(f"| `{x['name']}` | {MACS[x['name']]} | {sass(x)} | {w:.3f} | {1 / w:.2f} | "
          f"{4 / w:.2f} | {x['flops_per_clk_sm']:.0f} | {fmt(x['latency_cycles'], 1)} |")
    p("\n## Which instructions share an execution pipe\n")
    p("For comparable isolated times, a combined time near the maximum suggests overlap. "
      "A time near the sum suggests serialization. Strongly imbalanced pairs are inconclusive. "
      "Timing alone cannot identify a hardware unit.\n")
    p("| A | B | T_AB / max | T_AB / (T_A + T_B) | verdict |")
    p("|---|---|---|---|---|")
    for x in r["pipes"]:
        verdict = x["verdict"]
        if min(x["T_A"], x["T_B"]) < 0.25 * max(x["T_A"], x["T_B"]):
            verdict = "inconclusive (imbalanced)"
        p(f"| `{x['A']}` | `{x['B']}` | {x['ratio_to_max']:.2f} | {x['ratio_to_sum']:.2f} | {verdict} |")
    p("\n## Shared memory (`ld.shared`)\n")
    p("| access | cyc/warp-instr/SM | bytes/clk/SM | note |")
    p("|---|---|---|---|")
    for x in r["shared"]:
        if "latency_cycles" in x:
            p(f"| {x['name']} | | | latency {fmt(x['latency_cycles'], 1)} cycles |")
        else:
            p(f"| {x['name']} | {x['cycles_per_warp_instr_sm']:.2f} | {x['bytes_per_clk_sm']:.1f} | |")
    p("\n## Global memory\n")
    p("Dependent pointer-chase latency (one thread, includes the address `mad.wide`, about 4 cycles):\n")
    p("| level | cycles per load |")
    p("|---|---|")
    for x in r["global_latency"]:
        p(f"| {x['name']} | {x['latency_cycles']:.0f} |")
    p("\nStreaming read bandwidth (`ld.global.nc.v4`, whole GPU):\n")
    p("| working set | GB/s | bytes/clk/SM |")
    p("|---|---|---|")
    for x in r["global_bandwidth"]:
        p(f"| {x['name']} | {x['GB_per_s']:.0f} | {x['bytes_per_clk_sm']:.1f} |")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python to_markdown.py input.json")
    main(sys.argv[1])
