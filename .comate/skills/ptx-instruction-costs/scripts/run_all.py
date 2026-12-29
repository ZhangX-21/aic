"""Collect separate ALU, memory and pipe microbenchmarks on visible CUDA device 0."""

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import time

import torch

from alu import alu_bench as ab, pipes_bench
from memory import mem_ptx
from common.gpu_ptx import Module


def alu_results(quick):
    rows = []
    for e in ab.ALU:
        iters = 100 if e[0].startswith(("div", "sqrt.rn", "popc", "clz", "brev", "sin", "shfl")) else 200
        rows.append(ab.measure(e, iters=iters // (2 if quick else 1)))
    for m in ab.MMA:
        r = ab.measure(m, is_mma=True, ch=8, unroll=16, iters=25 if quick else 50)
        r["flops_per_mma"] = m[6]
        r["flops_per_clk_sm"] = r["warp_instr_per_clk_sm"] * m[6]
        rows.append(r)
    return rows


def _run(ptx, warps, nblocks, iters, s0=0, s1=0, dyn=0):
    mod = Module(ptx)
    fn = mod.function("bench", dyn)
    out = torch.zeros(1 << 18, dtype=torch.int64, device="cuda")
    mod.launch(fn, (nblocks, 1, 1), (32 * warps, 1, 1), [out, iters, s0, s1], dyn)
    torch.cuda.synchronize()
    return out[:nblocks].cpu().tolist()


def shared_results():
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    rows = []
    el = _run(mem_ptx.gen_shared_latency(), 1, 1, 200)
    rows.append({"name": "ld.shared.u32 (dependent, latency)", "latency_cycles": el[0] / (16 * 200)})
    for stride, vec in [(1, 1), (2, 1), (4, 1), (8, 1), (16, 1), (32, 1), (1, 2), (1, 4)]:
        iters, unroll, warps = 200, (16 if vec == 1 else 8 if vec == 2 else 8), 32
        el = _run(mem_ptx.gen_shared_throughput(stride, vec, unroll), warps, nsm, iters, dyn=120 * 1024)
        c = statistics.median(el)
        winstr = warps * unroll * iters / c
        rows.append({"name": f"ld.shared.b32 x{vec} stride={stride} words",
                     "warp_instr_per_clk_sm": winstr,
                     "cycles_per_warp_instr_sm": 1 / winstr,
                     "bytes_per_clk_sm": winstr * 32 * 4 * vec})
    return rows


def _chain(lines, nwords):
    perm = torch.randperm(lines, device="cuda")
    nxt = torch.zeros(nwords, dtype=torch.int32, device="cuda")
    nxt[perm * 32] = (perm.roll(-1) * 32).to(torch.int32)
    return nxt


def global_latency():
    rows = []
    for label, op, lines in [("L1 hit (16 KB, ld.global.ca)", "ca", 128),
                             ("L2 hit (16 MB, ld.global.cg)", "cg", 131072),
                             ("DRAM (1 GB, ld.global.cg)", "cg", 8 * 1024 * 1024)]:
        buf = _chain(lines, lines * 32)
        hops = 4096 if lines <= 128 else 20000
        mod = Module(mem_ptx.gen_global_chase(op, 8))
        fn = mod.function("bench")
        out = torch.zeros(1 << 18, dtype=torch.int64, device="cuda")
        ptr = buf.data_ptr()
        n = hops // 8
        mod.launch(fn, (1, 1, 1), (1, 1, 1), [out, n, ptr & 0xFFFFFFFF, ptr >> 32])
        torch.cuda.synchronize()
        rows.append({"name": label, "latency_cycles": out[0].item() / (n * 8)})
    return rows


def global_bandwidth(sm_clock_hz):
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    mod = Module(mem_ptx.gen_global_stream())
    fn = mod.function("bw")
    rows = []
    for label, mbytes, reps in [("8 MiB working set", 8, 800), ("32 MiB working set", 32, 200), ("2 GiB working set", 2048, 5)]:
        buf = torch.randn(mbytes * 1024 * 1024 // 4, device="cuda")
        nvec = buf.numel() // 4
        args = [buf, nvec, reps]
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        mod.launch(fn, (nsm * 8, 1, 1), (256, 1, 1), args)
        torch.cuda.synchronize()
        ev0.record()
        mod.launch(fn, (nsm * 8, 1, 1), (256, 1, 1), args)
        ev1.record()
        torch.cuda.synchronize()
        sec = ev0.elapsed_time(ev1) / 1e3
        bps = buf.numel() * 4 * reps / sec
        rows.append({"name": label, "bytes_per_sec": bps, "GB_per_s": bps / 1e9,
                     "bytes_per_clk_sm": bps / sm_clock_hz / nsm})
    return rows


def sm_clock():
    """SM clock from the FFMA run: cycles in kernel / wall time of a longer launch."""
    e = next(m for m in ab.ALU if m[0] == "fma.rn.f32")
    ptx = ab.gen_alu(e, 8, 16)
    mod = Module(ptx)
    fn = mod.function("bench", 120 * 1024)
    out = torch.zeros(1 << 18, dtype=torch.int64, device="cuda")
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    args = [out, 2000, *ab._SEEDS["f32"]]
    mod.launch(fn, (nsm, 1, 1), (1024, 1, 1), args, 120 * 1024)
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    mod.launch(fn, (nsm, 1, 1), (1024, 1, 1), args, 120 * 1024)
    ev1.record()
    torch.cuda.synchronize()
    return statistics.median(out[:nsm].cpu().tolist()) / (ev0.elapsed_time(ev1) / 1e3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Halve the ALU loop counts")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"File already exists: {args.output}")
    prop = torch.cuda.get_device_properties(0)
    if prop.shared_memory_per_block_optin < 152 * 1024:
        parser.error("The shared-memory tests need 152 KiB per block")
    from common.gpu_ptx import ARCH, CUDA_BIN, PTX_VERSION
    tool = subprocess.check_output([str(Path(CUDA_BIN) / "ptxas"), "--version"], text=True)
    t0 = time.time()
    res = {"device": prop.name, "sms": prop.multi_processor_count,
           "cc": f"{prop.major}.{prop.minor}", "torch": torch.__version__,
           "ptx_target": ARCH, "ptx_version": PTX_VERSION, "ptxas": tool.strip(),
           "cuda": torch.version.cuda, "quick": args.quick}
    res["sm_clock_hz"] = sm_clock()
    res["alu"] = alu_results(args.quick)
    res["pipes"] = [pipes_bench.overlap(a, b) for a, b in pipes_bench.PAIRS]
    res["shared"] = shared_results()
    res["global_latency"] = global_latency()
    res["global_bandwidth"] = global_bandwidth(res["sm_clock_hz"])
    res["seconds"] = time.time() - t0
    with args.output.open("x") as out:
        json.dump(res, out, indent=1)
        out.write("\n")
    print(f"wrote {args.output} in {res['seconds']:.0f}s, target {ARCH}")


if __name__ == "__main__":
    main()
