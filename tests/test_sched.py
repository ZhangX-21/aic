"""sched IR: text round trip, schema and resource checks, lowering equals the default template bit for bit."""

import os
import subprocess
import sys
import tempfile

import numpy as np

from aic.core.errors import PolyUnsupported
from aic.sched.ir import Program, SchemaError, matmul_fma, matmul_tc
from aic.core.codegen.nvgpu.matmul.lowering import blocks_per_sm, lower_schedule, smem_bytes, validate_explicit
from aic.problems.matmul import MatmulProblem
from aic.sched.lower import Plan
from aic.sched.nvgpu.target import A100, B200


def check(program, shape=None):
    problem = MatmulProblem(*(shape or (4096, 4096, 4096)))
    _, plan = lower_schedule(problem, Plan(program).schedule(problem))
    validate_explicit(plan, B200)
    validate_explicit(plan, A100)
    return plan


def expect(exc, fn):
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"{exc.__name__} not raised")


def test_static_schedule():
    p = matmul_tc()
    assert Program.from_text(p.to_text()).to_text() == p.to_text()
    assert Program.from_text(matmul_fma().to_text()).ops == matmul_fma().ops
    expect(SchemaError, lambda: Program().add("tile", level="block"))
    expect(SchemaError, lambda: Program().add("nope"))
    expect(SchemaError, lambda: Program().add("instr", op="fma", extra=1))
    expect(SchemaError, lambda: Program().add("raster", group_m="8"))
    assert smem_bytes(check(p)) == 4 * (128 * 16 + 16 * 128) * 4
    assert smem_bytes(check(matmul_tc(block=(128, 128, 32), stages=2, swizzle=False))) == 2 * (128 * 36 + 32 * 136) * 4
    for profile in (A100, B200):
        assert blocks_per_sm(check(p), profile) == 2
        assert blocks_per_sm(check(matmul_tc(block=(128, 256, 32), warp=(64, 64), stages=3)), profile) == 1
    expect(PolyUnsupported, lambda: check(matmul_tc(block=(128, 256, 32), stages=4), None))
    check(p, (4096, 4096, 4096))
    expect(PolyUnsupported, lambda: check(matmul_tc(block=(128, 256, 32), stages=5), None))     # 240 KiB exceeds the CTA limit
    expect(PolyUnsupported, lambda: check(matmul_tc(block=(256, 256, 32), warp=(32, 32)), None))  # 2048 threads
    expect(PolyUnsupported, lambda: check(matmul_tc(warp=(48, 64)), None))                      # warp tile does not divide
    expect(PolyUnsupported, lambda: check(matmul_tc(stages=2, multistage=True), None))          # multistage needs >= 3 stages
    expect(PolyUnsupported, lambda: check(matmul_tc(stages=2, at="use"), None))                 # deferred rounding needs multistage
    expect(PolyUnsupported, lambda: check(matmul_tc(round="bogus"), None))
    expect(PolyUnsupported, lambda: check(matmul_tc(group_m=0), None))
    bad = matmul_tc()
    bad.ops[2][1]["pad"] = 4                                                                    # swizzle with padding
    expect(PolyUnsupported, lambda: check(bad, None))
    print("PASS  static checks")


# every variant must reproduce the default mma.sync kernel bit for bit: they only move work around, the k order of each
# accumulator is the same and the three rounding forms agree on finite values
VARIANTS = {
    "same": lambda: matmul_tc(),
    "cvt_lds": lambda: matmul_tc(via="lds", round="rna", swizzle=False),
    "int_load": lambda: matmul_tc(round="rna_int", at="load"),
    "cutlass_mid": lambda: matmul_tc(at="mid"),
    "group1": lambda: matmul_tc(group_m=1),
    "bk32_s3": lambda: matmul_tc(block=(128, 128, 32), stages=3),
    "pad_nomultistage": lambda: matmul_tc(block=(128, 128, 32), stages=2, swizzle=False, round="rna_int"),
    "sync": lambda: matmul_tc(stages=0, round="rna", swizzle=False),
}


def lowering(shapes=((1024, 1024, 1024), (1000, 1000, 1000), (300, 516, 76))):
    code = ("import torch,aic,sys,numpy as np\ntorch.manual_seed(0)\nM,K,N=map(int,sys.argv[2:5])\n"
            "a=torch.randn(M,K,device='cuda');b=torch.randn(K,N,device='cuda')\n"
            "g=torch.compile(lambda x,y:x@y,backend=aic.aic_backend,dynamic=False)\nnp.save(sys.argv[1],g(a,b).cpu().numpy())\n")
    # Compare variants of the same mma.sync template. The standalone SM100
    # kernel has a different accumulation order even with identical inputs.
    base = dict(os.environ, AIC_TARGET="cuda", AIC_TF32="1", AIC_COMPILE_MODE="poly",
                AIC_TILING_MODE="default", AIC_SELECT="heuristic")
    base.pop("AIC_SCHED", None)
    with tempfile.TemporaryDirectory() as d:
        for shape in shapes:
            outs = {}
            for tag, make in [("default", None)] + list(VARIANTS.items()):
                env = dict(base)
                if make is not None:
                    path = os.path.join(d, tag + ".mlir")
                    open(path, "w").write(make().to_text())
                    env["AIC_SCHED"] = path
                f = os.path.join(d, f"{tag}_{shape[0]}.npy")
                subprocess.run([sys.executable, "-c", code, f, *map(str, shape)], env=env, check=True)
                outs[tag] = np.load(f)
            for tag in VARIANTS:
                assert np.array_equal(outs["default"], outs[tag]), f"{tag} differs from default at {shape}"
    print(f"PASS  lowering: {len(VARIANTS)} schedule programs reproduce the default mma.sync kernel bit for bit on {len(shapes)} shapes")


if __name__ == "__main__":
    test_static_schedule()
    if os.environ.get("AIC_TEST_DEVICE") == "cuda":
        lowering()
