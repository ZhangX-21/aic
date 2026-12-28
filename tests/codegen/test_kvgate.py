import pytest

from aic.problems.hca.kvgate import KvGateProblem
from aic.core.codegen.nvgpu.sm100.hca.input_lowering import lower_kvgate, KvGatePlan


def test_geometry():
    assert lower_kvgate(KvGateProblem(8, 1024, 4096, 4160)) == KvGatePlan((128, 1, 1), (32, 1, 1))


@pytest.mark.parametrize("args", [(17, 1024, 4096, 4096), (1, 1023, 4096, 4096), (1, 1024, 4096, 4095)])
def test_reject(args):
    with pytest.raises(ValueError):
        lower_kvgate(KvGateProblem(*args))


@pytest.mark.parametrize("t,box,warps", [(0, 16, 1), (9, 16, 2), (1, 64, 1), (1, 16, 0)])
def test_launch_bounds(t, box, warps):
    with pytest.raises(ValueError):
        lower_kvgate(KvGateProblem(t, 1024, 4096, 4096), box, warps)


@pytest.mark.parametrize("t", [1, 8, 9, 15, 16])
def test_reduction(t):
    from aic.core.codegen.nvgpu.sm100.hca.kvgate import gen_kvgate_ms_kernel
    _, text = gen_kvgate_ms_kernel(dict(T=t, N=1024, K=4096, XS=4096))
    assert ("llvm.atomicrmw" in text) == (t <= 8 or t == 16)
