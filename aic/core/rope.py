"""Interleaved rotation shared by tensor semantics and packed lowering."""

from aic.core.dialects import arith, math


def rotate_components(b, real, imag, cosine, sine, *, inverse):
    # The inverse rounds real * sine before fusing imag * cosine.
    # Negating sine on the forward path would round the other product.
    imag_sine = arith.mulf(b, imag, sine)
    if inverse:
        x = math.fma(b, real, cosine, imag_sine)
        y = math.fma(b, imag, cosine, arith.negf(b, arith.mulf(b, real, sine)))
    else:
        x = math.fma(b, real, cosine, arith.negf(b, imag_sine))
        y = math.fma(b, real, sine, arith.mulf(b, imag, cosine))
    return x, y
