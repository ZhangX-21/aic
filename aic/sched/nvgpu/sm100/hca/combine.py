"""Choose HCA combine specialization and the compatible reduction order."""


def serial_reduction(tiles, gluon_version):
    if gluon_version is None:
        from importlib.metadata import PackageNotFoundError, version
        try:
            gluon_version = version("triton")
        except PackageNotFoundError:
            return False
    return tiles == 18 and gluon_version.split("+")[0] == "3.7.1"


def combine_schedule(p, counters, specialize, gluon_version):
    return (specialize and p.tokens * 16 <= counters,
            specialize and p.tokens * 16 * 512 // 8 <= counters * 128,
            serial_reduction(p.tiles, gluon_version))
