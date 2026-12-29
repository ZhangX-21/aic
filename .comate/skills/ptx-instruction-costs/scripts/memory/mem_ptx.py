"""PTX generators for shared-memory and global-memory microbenchmarks."""

from alu.alu_bench import _epilogue, _prologue
from common.gpu_ptx import PTX_HEADER

_SM_BYTES = 32768


def _shared_init(words):
    # Every thread fills sm[i] with the absolute shared address of word (i + 32) % words.
    return (f"  .shared .align 16 .b8 sm[{_SM_BYTES}];\n"
            "  mov.u32 %base, sm;\n  mov.u32 %ntl, %ntid.x;\n  mov.u32 %i, %rtid;\n"
            "INIT:\n"
            f"  add.u32 %t0, %i, 32;\n  rem.u32 %t0, %t0, {words};\n"
            "  shl.b32 %t0, %t0, 2;\n  add.u32 %t0, %t0, %base;\n"
            "  shl.b32 %t1, %i, 2;\n  add.u32 %t1, %t1, %base;\n"
            "  st.shared.u32 [%t1], %t0;\n  add.u32 %i, %i, %ntl;\n"
            f"  setp.lt.u32 %p, %i, {words};\n  @%p bra INIT;\n  bar.sync 0;\n")


def gen_shared_latency(words=4096, unroll=16):
    s = _prologue("bench", "  .reg .u32 %base, %ntl, %i, %a;\n")
    s += _shared_init(words)
    s += "  shl.b32 %a, %rtid, 2;\n  add.u32 %a, %a, %base;\n"
    s += "  bar.sync 0;\n  mov.u64 %ck0, %clock64;\nLOOP:\n"
    s += "".join("  ld.volatile.shared.u32 %a, [%a];\n" for _ in range(unroll))
    s += "  sub.u32 %it, %it, 1;\n  setp.ne.u32 %p, %it, 0;\n  @%p bra LOOP;\n"
    s += "  mov.u32 %t0, %a;\n"
    return PTX_HEADER + s + _epilogue("%t0")


def gen_shared_throughput(stride_words=1, vec=1, unroll=16):
    """Independent loads; lane i reads at word i*stride_words (stride 1 = conflict free)."""
    regs = "  .reg .u32 %base, %ntl, %i, %a, %v<64>;\n"
    s = _prologue("bench", regs) + _shared_init(4096)
    s += (f"  mul.lo.u32 %a, %rtid, {stride_words * 4 * vec if vec > 1 and stride_words == 1 else stride_words * 4};\n"
          "  and.b32 %a, %a, 4095;\n  add.u32 %a, %a, %base;\n")
    s += "  bar.sync 0;\n  mov.u64 %ck0, %clock64;\nLOOP:\n"
    for k in range(unroll):                      # distinct destinations: loads stay alive
        off = (k % 8) * 512
        b = k * vec
        if vec == 1:
            s += f"  ld.volatile.shared.b32 %v{b}, [%a+{off}];\n"
        elif vec == 2:
            s += f"  ld.volatile.shared.v2.b32 {{%v{b}, %v{b + 1}}}, [%a+{off}];\n"
        else:
            s += f"  ld.volatile.shared.v4.b32 {{%v{b}, %v{b + 1}, %v{b + 2}, %v{b + 3}}}, [%a+{off}];\n"
    s += "  sub.u32 %it, %it, 1;\n  setp.ne.u32 %p, %it, 0;\n  @%p bra LOOP;\n"
    s += "  mov.u32 %t0, 0;\n" + "".join(f"  xor.b32 %t0, %t0, %v{j};\n" for j in range(unroll * vec))
    return PTX_HEADER + s + _epilogue("%t0")


def gen_global_chase(op="ca", unroll=8):
    """One thread follows a pointer chain: idx = buf[idx] (word indices)."""
    regs = "  .reg .u32 %idx, %n, %j;\n  .reg .u64 %buf, %ad;\n"
    s = _prologue("bench", regs)
    # chase buffer address arrives split in ps0/ps1 (pout is the result area)
    s += ("  mov.b64 %buf, {%s0, %s1};\n  mov.u32 %idx, 0;\n  mov.u32 %n, %it;\n"
          # pass 1: warm the caches (untimed)
          "WARM:\n"
          "  mad.wide.u32 %ad, %idx, 4, %buf;\n"
          f"  ld.global.{op}.u32 %idx, [%ad];\n"
          "  sub.u32 %n, %n, 1;\n  setp.ne.u32 %p, %n, 0;\n  @%p bra WARM;\n"
          "  mov.u32 %n, %it;\n  bar.sync 0;\n  mov.u64 %ck0, %clock64;\nLOOP:\n")
    for _ in range(unroll):
        s += f"  mad.wide.u32 %ad, %idx, 4, %buf;\n  ld.global.{op}.u32 %idx, [%ad];\n"
    s += "  sub.u32 %n, %n, 1;\n  setp.ne.u32 %p, %n, 0;\n  @%p bra LOOP;\n"
    s += "  mov.u32 %t0, %idx;\n"
    return PTX_HEADER + s + _epilogue("%t0")


def gen_global_stream(vec_loads=4):
    return PTX_HEADER + """
.visible .entry bw(.param .u64 pbuf, .param .u32 pnvec, .param .u32 preps)
{
  .reg .u32 %rt, %cta, %nt, %nc, %gid, %stride, %nvec, %reps, %i;
  .reg .u64 %buf, %ad;
  .reg .f32 %v<4>, %acc;
  .reg .pred %p, %q;
  ld.param.u64 %buf, [pbuf];
  ld.param.u32 %nvec, [pnvec];
  ld.param.u32 %reps, [preps];
  mov.u32 %rt, %tid.x;  mov.u32 %cta, %ctaid.x;
  mov.u32 %nt, %ntid.x;  mov.u32 %nc, %nctaid.x;
  mad.lo.u32 %gid, %cta, %nt, %rt;
  mul.lo.u32 %stride, %nc, %nt;
  mov.f32 %acc, 0f00000000;
REP:
  mov.u32 %i, %gid;
LOOP:
  mul.wide.u32 %ad, %i, 16;
  add.u64 %ad, %ad, %buf;
  ld.global.nc.v4.f32 {%v0, %v1, %v2, %v3}, [%ad];
  add.f32 %acc, %acc, %v0;  add.f32 %acc, %acc, %v1;
  add.f32 %acc, %acc, %v2;  add.f32 %acc, %acc, %v3;
  add.u32 %i, %i, %stride;
  setp.lt.u32 %p, %i, %nvec;
  @%p bra LOOP;
  sub.u32 %reps, %reps, 1;
  setp.ne.u32 %q, %reps, 0;
  @%q bra REP;
  setp.eq.f32 %p, %acc, 0f4640E400;
  @%p st.global.f32 [%buf], %acc;
  ret;
}
"""
