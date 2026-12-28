"""Opt-in CUDA event timing for dense GEMM and fused writeback templates."""

import os
from dataclasses import replace
from functools import lru_cache, partial
from hashlib import sha256
from statistics import median
from typing import NamedTuple

import torch
from torch._subclasses.fake_tensor import unset_fake_temporarily

from aic.problems.matmul import MatmulProblem
from aic.core.linalg import Array
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.common.schedule import MmaSyncSchedule, SimtSchedule
from aic.sched.nvgpu.target import NvidiaTarget
from aic.sched.select import MatmulOptions, matmul_candidates

from aic.targets.nvgpu.runtime import Launcher, load_kernels
from aic.core.codegen.nvgpu.matmul.contraction import contraction_problem, emit_contraction
from aic.core.codegen.nvgpu.matmul.lowering import lower_schedule
from .runtime import bind_stages, bind_tensor_maps


def _device():
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("run matmul autotuning before CUDA graph capture")
    return torch.cuda.current_device()


def _capture_launch(launch, args):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    captured = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        captured.capture_begin(capture_error_mode="thread_local")
        try:
            for _ in range(8):
                launch(args)
        finally:
            captured.capture_end()
    torch.cuda.current_stream().wait_stream(stream)
    return captured.replay


def _time_replay(run, rounds=7):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(rounds + 1)]
    events[0].record()
    for event in events[1:]:
        run()
        event.record()
    events[-1].synchronize()
    return median(a.elapsed_time(b) for a, b in zip(events, events[1:]))


def _time_launch(launch, args, *, graph):
    """Replay short standalone kernels together to exclude Python dispatch gaps."""
    launch(args)
    if graph:
        run = _capture_launch(launch, args)
    else:
        def run():
            for _ in range(5):
                launch(args)
    run()
    return _time_replay(run)


def _measure(kernels, shapes, device, chip, specs=None, programs=None):
    # The backend may run under fake tensor tracing. Never benchmark on user storage.
    with unset_fake_temporarily(), torch.no_grad():
        args = [torch.zeros(shape, dtype=torch.float32, device=device) for shape in shapes]
        maps = {i: sp.tensor_maps for i, sp in enumerate(specs or ()) if sp.tensor_maps}

        def patch(ptx):
            for i, descriptors in maps.items():
                ptx = descriptors.patch(ptx, f"tune_{i}", len(args))
            return ptx

        funcs = [k[0] for k in kernels]
        if programs:
            for program in programs.values():
                if program.padding:
                    funcs.extend(program.padding.functions())
                if program.reduction:
                    funcs.append(program.reduction.text)
        mod = load_kernels(funcs, chip, patch=patch)
        try:
            times = []
            for i, (_, grid, block, smem, scalars) in enumerate(kernels):
                if i in maps:
                    launch = bind_tensor_maps(maps[i], mod, f"tune_{i}", specs[i], len(args))
                else:
                    launch = Launcher(mod, f"tune_{i}", grid, block, smem, len(args), scalars)
                if programs and i in programs:
                    launch = bind_stages(programs[i], mod, launch)
                times.append(_time_launch(launch, args, graph=programs is not None))
            return min(range(len(times)), key=times.__getitem__)
        finally:
            mod.unload()


class _MmaKey(NamedTuple):
    tile: tuple
    options: tuple
    parts: int
    fold_zero: bool


def tune_matmul(M, N, K, tiles, accumulate, *, chip):
    # MMA options are dictionaries. Freeze them only at the cache boundary.
    keys = tuple(_MmaKey(s.tile, tuple(sorted(s.options.items())), s.parts, s.fold_zero)
                 if isinstance(s, MmaSyncSchedule) else s for s in tiles)
    flags = tuple(sorted((k, v) for k, v in os.environ.items()
                         if k.startswith(("AIC_TC_", "AIC_MM_", "AIC_DBG_")) or
                         k in ("AIC_MAXREG", "AIC_VEC", "AIC_SM100A_AS")))
    return tiles[_tune(M, N, K, keys, accumulate, _device(), chip, flags)]


@lru_cache(maxsize=128)
def _tune(M, N, K, tiles, accumulate, device, chip, flags):
    from aic.core.codegen.nvgpu.matmul.compiler import emit_program

    problem = MatmulProblem(M, N, K)
    kernels, programs, specs, indices = [], {}, [], []
    for index, tile in enumerate(tiles):
        schedule = tile
        if isinstance(tile, _MmaKey):
            schedule = MmaSyncSchedule(tile.tile, dict(tile.options), tile.parts, tile.fold_zero)
        elif isinstance(tile, tuple):
            schedule = SimtSchedule(tile)
        i = len(kernels)
        try:
            if accumulate:
                # Poly keeps the preceding fill. _measure supplies its own initialized C.
                if schedule.parts != 1 or getattr(schedule, "pad_inputs", False):
                    continue
                backend, plan = lower_schedule(problem, schedule, target=NvidiaTarget(chip))
                arrays = [Array(key, list(shape)) for key, shape in zip("ABC", problem.buffer_shapes, strict=True)]
                kernel = backend.emit(plan, f"tune_{i}", arrays=arrays, accumulate=True)
            else:
                program = emit_program(problem, schedule, f"tune_{i}", f"reduce_{i}", target=NvidiaTarget(chip))
                if program.reduction or program.padding:
                    programs[i] = program
                kernel = program.product
        except PolyUnsupported:
            continue
        specs.append(kernel)
        indices.append(index)
        kernels.append((kernel.text, kernel.grid, kernel.block, kernel.smem, kernel.scalars))
    if not indices:
        raise PolyUnsupported("no legal standalone GEMM candidate")
    winner = _measure(kernels, problem.buffer_shapes, device, chip, specs, programs)
    return indices[winner]


def _contraction_candidates(st, m, epi, chip, tf32):
    problem = contraction_problem(st, m, epi)
    options = MatmulOptions(tf32=tf32, fused=epi is not None)
    ordinal = 0
    for schedule in matmul_candidates(problem, NvidiaTarget(chip), options):
        try:
            backend, plan = lower_schedule(problem, schedule, target=NvidiaTarget(chip))
            variants = epi.variants(chip, 2 if tf32 else plan.output_tile[1]) if epi else (None,)
            for variant in variants:
                build = partial(emit_contraction, st, m=m, plan=plan, epilogue=variant,
                                emit=backend.emit, zero_init=True)
                yield build(f"tune_{ordinal}"), build
                ordinal += 1
        except PolyUnsupported:
            continue


# Cache indices only. Keeping the generated kernels would retain large IR strings and user graphs.
_winners = {}


def tune_contraction(st, idx, m, epi, chip, tf32):
    device = _device()
    candidates = list(_contraction_candidates(st, m, epi, chip, tf32))
    if not candidates:
        raise PolyUnsupported("no legal matmul template")
    specs, builders = zip(*candidates)
    if len(specs) == 1:
        return builders[0](idx)
    kernels = [(sp.text, sp.grid, sp.block, sp.smem, getattr(sp, "scalars", ())) for sp in specs]
    digest = sha256()
    for text, *config in kernels:
        digest.update(text.encode())
        digest.update(repr(config).encode())
    key = device, chip, os.getenv("AIC_MAXREG"), os.getenv("AIC_SM100A_AS"), digest.digest()
    winner = _winners.get(key)
    if winner is None:
        winner = _measure(kernels, [a.shape for a in specs[0].arrays], device, chip, specs)
        _winners[key] = winner
        if len(_winners) > 128:
            _winners.pop(next(iter(_winners)), None)
    return builders[winner](idx)


# Keep decisions only. Graphs and scratch buffers belong to one measurement.
_mm_choices = {}


def _race_mm(run, inputs):
    def native(args):
        return run(*args)

    def library(args):
        return torch.mm(*args)

    replays = []
    for launch in (native, library):
        launch(inputs)
        replay = _capture_launch(launch, inputs)
        replay()
        replays.append(replay)
    # Alternate the order to reduce clock drift. Equal times favor torch.
    times = [0.0, 0.0]
    for i in (0, 1, 1, 0):
        times[i] += _time_replay(replays[i], rounds=3)
    return times[0] >= times[1]


def _kernel_key(kernel):
    if kernel is None:
        return None
    return sha256(kernel.text.encode()).digest(), replace(kernel, text="")


def prefer_torch_mm(run, problem, device, tf32, *, program, chip):
    """Compare standalone dense MM once per device, precision and generated kernel."""
    if torch.backends.cuda.matmul.allow_tf32 != tf32:
        return False
    with torch.cuda.device(device), unset_fake_temporarily(), torch.no_grad(), torch.autocast("cuda", enabled=False):
        if torch.cuda.is_current_stream_capturing():
            return False
        signature = (_kernel_key(program.product), _kernel_key(program.reduction),
                     program.workspace, program.padding)
        key = (torch.cuda.current_device(), chip, problem, tf32, signature,
               os.getenv("AIC_MAXREG"), os.getenv("AIC_SM100A_AS"))
        cached = _mm_choices.get(key)
        if cached is not None:
            return cached
        try:
            inputs = [torch.zeros(shape, device=device, dtype=torch.float32)
                      for shape in problem.buffer_shapes[:2]]
            choice = _race_mm(run, inputs)
        except torch.cuda.OutOfMemoryError:
            return False
        _mm_choices[key] = choice
        if len(_mm_choices) > 128:
            _mm_choices.pop(next(iter(_mm_choices)))
        return choice
