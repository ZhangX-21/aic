"""ISL tile footprints and portable SIMT ranking."""

import islpy as isl

# ---- isl analysis ---------------------------------------------------------------------------------------------------
def analyze(st, m, BM, BN, BK):
    """Counts derived by isl from the statement st (a matched contraction, m = dims of y, x, k and operand indices)."""
    nd = st.ndim
    names = [f"d{i}" for i in range(nd)]
    dom = "S[" + ", ".join(names) + "]"
    bounds = " and ".join(f"0 <= d{i} < {b}" for i, b in enumerate(st.bounds))
    D = isl.Set(f"{{ {dom} : {bounds} }}")
    size = {m["y"]: BM, m["x"]: BN, m["k"]: BK}
    tiles = "T[" + ", ".join(f"t{i}" for i in range(nd)) + "]"
    cons = " and ".join(f"t{i} = floor(d{i}/{size[i]})" for i in range(nd))
    tile_set = D.apply(isl.Map(f"{{ {dom} -> {tiles} : {cons} }}"))
    ntile = {}
    for i in range(nd):
        proj = tile_set
        for j in reversed(range(nd)):
            if j != i:
                proj = proj.project_out(isl.dim_type.set, j, 1)
        ntile[i] = proj.count_val().to_python()
    full = isl.Set("{ " + dom + " : " + " and ".join(f"0 <= d{i} < {size[i]}" for i in range(nd)) + " }")
    ops = {"A": st.ins[m["a"]], "B": st.ins[m["b"]], "C": st.out}
    info = {"ntile": ntile, "blocks": ntile[m["y"]] * ntile[m["x"]], "ktiles": ntile[m["k"]]}
    for name, o in ops.items():
        idx = ", ".join(f"d{d}" for d in o.dims)
        acc = isl.Map(f"{{ {dom} -> {name}[{idx}] }}")
        foot = full.apply(acc).count_val().to_python()
        whole = D.apply(acc).count_val().to_python()
        missing = [d for d in range(nd) if d not in o.dims]
        reuse = 1
        for d in missing:
            reuse *= ntile[d]
        info[name] = {"tile_footprint": foot, "elements": whole, "loads": whole * (reuse if name != "C" else 1)}
    info["padded_flops"] = 2 * info["blocks"] * BM * BN * info["ktiles"] * BK
    info["traffic_bytes"] = 4 * (info["A"]["loads"] + info["B"]["loads"] + info["C"]["loads"])
    return info


class _Op:
    def __init__(self, dims):
        self.dims = dims


class _MatmulStmt:
    """C[y,x] += A[y,k] * B[k,x] with iteration dims (y, x, k) = (0, 1, 2)"""
    def __init__(self, M, N, K):
        self.ndim, self.bounds = 3, [M, N, K]
        self.ins, self.out = [_Op([0, 2]), _Op([2, 1])], _Op([0, 1])


def select_f32(M, N, K, tiles):
    """Rank SIMT tiles by padded arithmetic and memory traffic, without tensor-core calibration."""
    stmt = _MatmulStmt(M, N, K)
    dims = dict(y=0, x=1, k=2, a=0, b=1)

    def cost(tile):
        stats = analyze(stmt, dims, *tile[:3])
        # Approximate FP32 machine balance in FLOP/byte. This is a ranking, not a timing.
        return stats["padded_flops"] + 12 * stats["traffic_bytes"]

    return min(tiles, key=cost)
