"""Static latent decode shared by FX and imported graphs."""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class AttentionProblem:
    B: int
    H: int
    S: int
    dtype: str
    scale: float
    q: int
    kv: int
    form: str

    def validate_inputs(self):
        """The two arguments are Q and KV in either caller order."""
        if type(self.q) is not int or type(self.kv) is not int or (self.q, self.kv) not in ((0, 1), (1, 0)):
            raise ValueError("decode requires distinct Q and KV indices 0 and 1")
        if type(self.scale) not in (float, int) or not math.isfinite(self.scale):
            raise ValueError("decode requires a finite scale")
