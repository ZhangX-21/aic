"""Assign HCA partial tiles and late producers to tokens."""

from dataclasses import dataclass

from aic.sched.nvgpu.sm100.hca.combine import serial_reduction


@dataclass(frozen=True)
class PartialSchedule:
    tiles_per_token: int
    serial: bool


def validate_partial_mode(mode, tiles, metadata_ready):
    if type(metadata_ready) is not bool:
        raise ValueError("expected a boolean metadata readiness flag")
    if type(mode) is not int or mode not in (0, 1, 2):
        raise ValueError("unsupported partial tile mode")
    if tiles == 19 and mode == 2 and metadata_ready is not True:
        raise ValueError("unsupported Flash late update")


def partial_schedule(mode, *, tiles=18, gluon_version=None, metadata_ready=False):
    """Choose CTA ownership and Gluon-compatible query reduction order."""
    validate_partial_mode(mode, tiles, metadata_ready)
    return PartialSchedule(1 if mode == 2 else tiles, serial_reduction(tiles, gluon_version))


def core_schedule(late):
    # One resident CTA per counter, plus one independent producer per
    # token when the late path is enabled.
    return 6 if late else 0
