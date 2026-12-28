"""The `sched` dialect: a schedule program is a list of ops in one `sched.kernel` region.

Ops are MLIR operations of an unregistered dialect (generic form), so a program
is plain MLIR text: it can be printed, parsed, diffed, stored in an archive and
proposed by a search or a language model. Each op carries a schema; semantic
checks use state.checked_ops and physical limits are enforced by the target lowering.

Op set (each one traces back to a measured effect, see docs/DESIGN.md):
  scop        iteration domain and accesses as isl strings (the computation)
  tile        split the loop nest into a hierarchy: block / warp / thread tiles
  map         bind tile loops to hardware axes (grid, warp)
  promote     stage an operand through shared memory: stages, padding, copy kind;
              optional swizzle=1 XORs 16-byte chunks instead of padding rows (pad must be 0)
  fragment    how operands reach registers for the instruction, and rounding
              via: lds | ldmatrix; round: rna (cvt) | rna_int (add+mask) | rna_cutlass (abs/setp/add/selp,
              the form ptxas turns into FSETP + predicated IMAD) | trunc; optional at: load | use | mid
              says where the rounding is emitted (at the load, right before the mma that uses it, or halfway
              through the previous k-group); the three round forms give the same bits for finite values
  raster      order in which thread blocks are visited: group_m rows of tiles at a time (1 = plain row-major)
  accumulate  where the reduction accumulator lives
  instr       the compute instruction (mma shape or scalar FMA); optional pipe=1
              requests next-k fragments before the current mma (no gain on sm_80, ptxas
              already schedules it); optional multistage=1 selects the CUTLASS-style mainloop (stages >= 3);
              optional mbar=1 replaces the wait + barrier by mbarriers (measured slower, kept as an experiment)
  constrain   per-kernel resource limits (registers, resident blocks)
  attention   fused attention: kv rows per tile (bs), heads per CTA, kv splits (split-KV, merged by a second kernel)
              and the softmax form (online); the two GEMMs share one kv tile in shared memory (MLA: V = kv[..., :512])
"""

from aic.core.dtypes import bfloat16, float16

SCHEMA = {
    "scop": {"domain": str, "reads": str, "writes": str, "iters": [str], "dtype": str},
    "tile": {"level": str, "sizes": [int]},
    "map": {"level": str, "dims": [int], "to": [str]},
    "promote": {"operand": str, "space": str, "stages": int, "pad": int, "copy": str, "vec": int},
    "fragment": {"operand": str, "via": str, "round": str},
    "raster": {"group_m": int},
    "accumulate": {"operand": str, "space": str},
    "instr": {"op": str},
    "constrain": {"maxreg": int, "min_blocks": int},
    "attention": {"bs": int, "heads": int, "splits": int, "softmax": str},
}


# attributes that may be omitted (default 0 / absent)
OPTIONAL = {"instr": {"pipe": int, "multistage": int, "mbar": int}, "promote": {"swizzle": int},
            "fragment": {"at": str}}


class SchemaError(Exception):
    pass


def check_schema(op, attrs):
    if op not in SCHEMA:
        raise SchemaError(f"unknown op sched.{op}")
    want = SCHEMA[op]
    opt = OPTIONAL.get(op, {})
    for k, t in {**want, **{k: t for k, t in opt.items() if k in attrs}}.items():
        if k not in attrs:
            raise SchemaError(f"sched.{op}: missing attribute '{k}'")
        v = attrs[k]
        if isinstance(t, list):
            if not isinstance(v, (list, tuple)) or not all(type(x) is t[0] for x in v):
                raise SchemaError(f"sched.{op}.{k}: expected list of {t[0].__name__}")
        elif not isinstance(v, t) or (t is int and isinstance(v, bool)):
            raise SchemaError(f"sched.{op}.{k}: expected {t.__name__}, got {v!r}")
    extra = set(attrs) - set(want) - set(opt)
    if extra:
        raise SchemaError(f"sched.{op}: unexpected attributes {sorted(extra)}")


def _fmt(v):
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return str(v)


def _py(a):
    from mlir import ir

    a = a.maybe_downcast()
    if isinstance(a, ir.StringAttr):
        return a.value
    if isinstance(a, ir.IntegerAttr):
        return a.value
    if isinstance(a, ir.ArrayAttr):
        return [_py(x) for x in a]
    raise SchemaError(f"unsupported attribute {a}")


class Program:
    """An ordered list of (op, attrs). Order matters: ops are applied top to bottom."""

    def __init__(self, name="kernel"):
        self.name, self.ops = name, []

    def add(self, op, /, **attrs):
        check_schema(op, attrs)
        self.ops.append((op, attrs))
        return self

    def to_text(self):
        lines = [f'"sched.kernel"() ({{']
        for op, attrs in self.ops:
            body = ", ".join(f"{k} = {_fmt(v)}" for k, v in attrs.items())
            lines.append(f'  "sched.{op}"() {{{body}}} : () -> ()')
        lines.append(f'}}) {{sym_name = {_fmt(self.name)}}} : () -> ()')
        return "\n".join(lines) + "\n"

    @staticmethod
    def from_text(text):
        from mlir import ir

        with ir.Context() as ctx:
            ctx.allow_unregistered_dialects = True
            try:
                mod = ir.Module.parse(text)
            except ir.MLIRError as exc:
                raise SchemaError(f"invalid schedule MLIR: {exc}") from exc
            if len(mod.body.operations) != 1:
                raise SchemaError("expected exactly one sched.kernel")
            kernel = mod.body.operations[0]
            if (kernel.operation.name != "sched.kernel" or len(kernel.attributes) != 1 or "sym_name" not in kernel.attributes
                    or not isinstance(kernel.attributes["sym_name"].maybe_downcast(), ir.StringAttr)
                    or len(kernel.regions) != 1 or len(kernel.regions[0].blocks) != 1
                    or len(kernel.operands) or len(kernel.results) or len(kernel.regions[0].blocks[0].arguments)):
                raise SchemaError("expected one named, single-block sched.kernel")
            prog = Program(_py(kernel.attributes["sym_name"]))
            for op in kernel.regions[0].blocks[0].operations:
                name = op.operation.name
                if not name.startswith("sched.") or len(op.regions) or len(op.operands) or len(op.results):
                    raise SchemaError(f"foreign op {name} inside sched.kernel")
                attrs = {}
                for an in op.attributes:
                    attrs[an] = _py(op.attributes[an])
                # attribute order in MLIR is canonical (sorted); restore schema order
                order = list(SCHEMA.get(name[6:], {}))
                attrs = {k: attrs[k] for k in order if k in attrs} | \
                        {k: v for k, v in attrs.items() if k not in order}
                prog.add(name[6:], **attrs)
            return prog

    def __str__(self):
        return self.to_text()


def matmul_tc(block=(128, 128, 16), warp=(64, 64), stages=4, via="ldmatrix", round=None, at=None,
              pad=(4, 8), swizzle=True, group_m=8, multistage=None, maxreg=255, min_blocks=1):
    """TF32 tensor-core matmul schedule. Defaults are the best measured on A100 (docs/DESIGN.md, M2.6 to M2.15):
    128x128x16 block, 64x64 warp tile, 4 stages, swizzle, ldmatrix, CUTLASS-form rounding right before the mma,
    grouped rasterization."""
    if round is None:
        round = "rna_cutlass" if stages >= 2 else "rna"
    multistage = stages >= 3 if multistage is None else multistage
    at = at or ("use" if multistage and round != "trunc" else "load")
    p = Program("matmul_tc")
    p.add("tile", level="block", sizes=list(block)).add("tile", level="warp", sizes=list(warp))
    for opd, pd in zip("AB", pad):
        extra = {"swizzle": 1} if swizzle else {}
        p.add("promote", operand=opd, space="shared", stages=stages, pad=0 if swizzle else pd,
              copy="cp.async" if stages >= 2 else "sync", vec=4, **extra)
    p.add("fragment", operand="A", via=via, round=round, at=at).add("fragment", operand="B", via="lds", round=round, at=at)
    p.add("raster", group_m=group_m)
    p.add("accumulate", operand="C", space="register")
    p.add("instr", op="mma.m16n8k8.tf32", multistage=int(multistage))
    return p.add("constrain", maxreg=maxreg, min_blocks=min_blocks)


def matmul_fma(block=(128, 128, 8), thread=(8, 8), maxreg=255, min_blocks=1):
    p = Program("matmul_fma")
    p.add("tile", level="block", sizes=list(block)).add("tile", level="thread", sizes=list(thread))
    p.add("accumulate", operand="C", space="register").add("instr", op="fma")
    return p.add("constrain", maxreg=maxreg, min_blocks=min_blocks)


def attention_mma(dtype=bfloat16, heads=64, stages=2, splits=1, bs=32, maxreg=255):
    """Fused split-KV attention (MLA decode) on 16-bit tensor cores: mma.m16n8k16 with fp32 accumulate, cp.async kv
    pipeline, padded shared rows (one 16-byte chunk) read with ldmatrix / ldmatrix.trans, online softmax.
    The instruction follows the element type: this is where a data type selects its own back end."""
    if dtype not in (bfloat16, float16):
        raise SchemaError(f"sched.attention: no tensor-core back end for {dtype}")
    p = Program("attention_mma")
    p.add("tile", level="block", sizes=[heads, bs])
    p.add("promote", operand="KV", space="shared", stages=stages, pad=8, copy="cp.async", vec=8)
    p.add("fragment", operand="Q", via="ldmatrix", round="none").add("fragment", operand="KV", via="ldmatrix.trans", round="none")
    p.add("accumulate", operand="O", space="register")
    p.add("instr", op=f"mma.m16n8k16.{dtype}")
    p.add("attention", bs=bs, heads=heads, splits=splits, softmax="online")
    return p.add("constrain", maxreg=maxreg, min_blocks=1)


def fp8_gemm_tcgen05(bn=256, stages=4, cta_group=1, maxreg=255):
    """FP8 (e4m3) GEMM on the Blackwell tensor core, bf16 output with tensor-wise or row-wise scales (gpu_tc100.py, gpu_tc100_tma.py).
    cta_group=1: 128 x bn x 128 block tile, cp.async into the 128 B swizzled K-major layout, one thread issues tcgen05.mma
    (M=128, N=bn, K=32 per instruction), accumulator in tensor memory.
    cta_group=2: a pair of CTAs computes 256 x bn, operands arrive by TMA (each CTA loads its A rows and half of B), warp specialized
    (TMA / MMA / epilogue warps), persistent over tiles with two accumulator stages in tensor memory (2 * bn columns).
    Measured on B200 (docs/DESIGN.md, M2.27): 1 CTA bn=256 beats bn=128 by 40%, the persistent pair beats 1 CTA by 25% (8192^3)."""
    p = Program("fp8_gemm_tcgen05")
    p.add("tile", level="block", sizes=[128 * cta_group, bn, 128])
    for opd in "AB":
        p.add("promote", operand=opd, space="shared", stages=stages, pad=0, copy="tma" if cta_group == 2 else "cp.async", vec=16, swizzle=1)
    p.add("accumulate", operand="C", space="tmem")
    p.add("instr", op=f"tcgen05.mma.cta_group{cta_group}.f8f6f4")
    return p.add("constrain", maxreg=maxreg, min_blocks=1)


def fp8_gemm_mma(*, wide_loads=False):
    """One warp per tile. Narrow the N tile to contain register use with 32-byte loads."""
    p = Program("fp8_gemm_mma")
    p.add("tile", level="block", sizes=[16, 8, 128] if wide_loads else [16, 16, 64])
    p.add("accumulate", operand="C", space="register")
    return p.add("instr", op="mma.sync.m16n8k32.e4m3")
