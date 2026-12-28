"""The source gate runs without loading AIC, MLIR or CUDA."""

import unittest

from scripts.check_codegen import violations


class CodegenGuardTest(unittest.TestCase):
    def test_raw_instructions(self):
        for source in (
            'b.w(line)',
            'b.op("addi", a, b)',
            's = f"{r} = arith.{name} {x}, {y} : {ty}"',
            's = "gpu.module @kernels {" + text',
            's = f"llvm.inline_asm {text}"',
            'b.asm("griddepcontrol.wait;", "~{memory}")',
            'llvm.inline_asm(b, "griddepcontrol.launch_dependents;")',
            's = f"griddepcontrol.{kind};"',
        ):
            with self.subTest(source=source):
                self.assertTrue(violations(source.encode(), "kernel.py"))

    def test_dialect_calls_and_literals(self):
        source = b"""
def emit(b):
    '''nvvm.griddepcontrol replaces griddepcontrol.wait'''
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    b.op(arith.addi, x, y)
    llvm.call_intrinsic(b, "llvm.nvvm.fmax.ftz.f", args)
    llvm.inline_asm(b, "fma.rn.f32x2 $0, $1, $2, $3;")
    pipeline = "builtin.module(gpu.module(convert-gpu-to-nvvm))"
"""
        self.assertEqual(violations(source, "kernel.py"), [])
