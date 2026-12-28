"""Matmul call constraints and backend dispatch."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MatmulOptions:
    tf32: bool = False
    zero_init: bool = True
    fused: bool = False
    allow_workspace: bool = False
    batch: int | None = None


def _scheduler(target):
    if target.backend == "nvgpu":
        from .nvgpu import select

        return select
    raise ValueError(f"Unsupported scheduling backend: {target.backend}")


def matmul_schedules(problem, target, options, *, tune=None):
    """Yield the preferred schedule followed by legal fallbacks, evaluated lazily."""
    return _scheduler(target).matmul_schedules(problem, target, options, tune=tune)


def select_matmul(problem, target, options, *, tune=None):
    return next(matmul_schedules(problem, target, options, tune=tune))


def matmul_candidates(problem, target, options):
    return _scheduler(target).matmul_candidates(problem, target, options)
