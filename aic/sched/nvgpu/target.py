"""Architecture families and the devices used to calibrate our cost models."""

from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class NvidiaTarget:
    chip: str
    backend: ClassVar[str] = "nvgpu"

    def __post_init__(self):
        if not self.is_sm100:
            from aic.core.errors import PolyUnsupported

            raise PolyUnsupported(f"unsupported GPU target {self.chip!r}, expected the SM100 family")

    @property
    def profile(self):
        return A100 if self.chip == "sm_80" else B200

    @property
    def ptx_version(self):
        return "ptx80" if self.chip == "sm_80" else "ptx88"

    @property
    def supports_tcgen05(self):
        return self.chip in ("sm_100a", "sm_103a")

    @property
    def is_sm100(self):
        return self.chip in ("sm_100", "sm_100a", "sm_100f", "sm_103", "sm_103a", "sm_103f")


@dataclass(frozen=True)
class DeviceProfile:
    sms: int
    shared_per_block: int
    shared_per_sm: int
    registers_per_sm: int = 65536
    threads_per_sm: int = 2048
    threads_per_block: int = 1024
    tmem_columns: int = 0


# Keep the A100 resource model for offline schedule checks while SM80 is disabled.
A100 = DeviceProfile(108, 163 * 1024, 164 * 1024)
B200 = DeviceProfile(152, 227 * 1024, 228 * 1024, tmem_columns=512)


def supports_sm100_decode(capability, chip=None):
    """Physical decode kernels have only been qualified on compute capability 10.0."""
    return capability == (10, 0) and chip in (None, "sm_100", "sm_100a", "sm_100f")


def require_supported_device(device=None):
    """Validate the actual CUDA device independently of compiler overrides."""
    import torch

    capability = torch.cuda.get_device_capability(device)
    if capability not in ((10, 0), (10, 3)):
        from aic.core.errors import PolyUnsupported

        raise PolyUnsupported(f"unsupported CUDA capability {capability}, expected the SM100 family")


def resolve_chip(chip=None, device=None):
    """Resolve a GPU target. Offline compilation defaults to the SM100a template."""
    if chip is None:
        import os

        chip = os.getenv("AIC_CHIP")
    if chip is not None:
        NvidiaTarget(chip)
    if device is not None and device.type == "cuda":
        require_supported_device(device)
    elif device is None and chip is None:
        import torch

        if torch.cuda.is_available():
            require_supported_device()
    # The PTX compiler specializes the SM100a template for native SM103a.
    return chip or "sm_100a"


def native_chip(chip):
    """Specialize the SM100a template to the current device or assembler override."""
    import os

    if chip != "sm_100a":
        return chip
    if forced := os.getenv("AIC_SM100A_AS"):
        return forced
    import torch

    if torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3):
        return "sm_103a"
    return chip
