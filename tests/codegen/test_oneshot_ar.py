import pytest

from aic.problems.communication.oneshot_ar import OneShotProblem
from aic.core.errors import PolyUnsupported
from aic.core.codegen.nvgpu.sm100.communication.lowering import lower_oneshot


@pytest.mark.parametrize("m,h,w,g", [(0,4096,4,32), (17,4096,4,32), (1,7,4,32), (1,4096,1,32), (16,4096,4,31)])
def test_reject(m, h, w, g):
    with pytest.raises(PolyUnsupported):
        lower_oneshot(OneShotProblem(m, h, w), 16, g)


def test_slot_alignment():
    with pytest.raises(PolyUnsupported):
        lower_oneshot(OneShotProblem(8, 7, 4), 9)
    for m in (1, 6, 16):
        p = lower_oneshot(OneShotProblem(m, 4096, 4), 16, 32)
        assert (p.grid, p.slot_bytes) == (32, 131072)


@pytest.mark.parametrize("rows", range(1, 17))
def test_counter_stride(rows):
    p = lower_oneshot(OneShotProblem(rows, 4096, 4), 16)
    assert p.grid == 32 and p.vectors == rows * 512


@pytest.mark.parametrize("rows,width,world,capacity", [
    (True, 4096, 4, 16), (1, 2048, 4, 16), (1, 4096, 2, 16), (1, 4096, 4, 17),
])
def test_contract(rows, width, world, capacity):
    with pytest.raises(PolyUnsupported):
        lower_oneshot(OneShotProblem(rows, width, world), capacity)


@pytest.mark.parametrize("rows", [1, 6, 16])
def test_bind_before_collective(monkeypatch, rows):
    from unittest.mock import Mock
    from aic.core.implementations import implementations
    from aic.targets.nvgpu.sm100 import oneshot

    load, launcher = Mock(), Mock()
    monkeypatch.setattr(oneshot, "load_kernels", load)
    monkeypatch.setattr(oneshot, "Launcher", launcher)
    slot = 16 * 4096 * 2
    bases = tuple(i * 8 * slot for i in range(1, 5))
    targets = tuple(base + 2 * slot for base in bases)
    opts = dict(backend="nvgpu", route="kernel", exact=True, capacity=16, targets=targets, local=bases[2])
    with pytest.raises(PolyUnsupported):
        implementations.bind("oneshot_ar", problem=OneShotProblem(rows, 4096, 2), **opts)
    load.assert_not_called()
    kernel = implementations.bind("oneshot_ar", problem=OneShotProblem(rows, 4096, 4), **opts)
    text = load.call_args.args[0]
    assert "multimem" not in text
    assert text.count("st.relaxed.sys") == 8 and text.count("ld.relaxed.sys") == 4
    launcher.assert_called_once_with(load.return_value, "oneshot_ar", (32, 1, 1), (256, 1, 1),
                                     0, 3, scalars=(*targets, bases[2]), pdl=True)
    launcher.return_value.assert_not_called()
    args = [object(), object(), object()]
    kernel(args)
    launcher.return_value.assert_called_once_with(args)


def test_source_order_and_rounding():
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.importer.collective import import_oneshot
    from aic.core.dtypes import bfloat16, float32

    p = read_linalg(import_oneshot(OneShotProblem(3, 4096, 4)))
    assert [st.out.array.dtype for st in p.stmts] == [float32] * 3 + [bfloat16] * 2
    for rank, st in enumerate(p.stmts[:3], 1):
        assert st.ins[1].array.ssa == p.func_args[rank][0]
        if rank > 1:
            assert st.ins[0].array is p.stmts[rank - 2].out.array
