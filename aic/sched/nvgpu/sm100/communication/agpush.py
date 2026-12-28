"""Choose the polling width for TP4 push and broadcast."""


def validate_push_world(world: int):
    if type(world) is not int or world != 4:
        raise ValueError("SM100 push requires four ranks")


def push_threads(counters, poll):
    return next((n for n in (32, 64, 128, 256, 384, 512) if n * counters >= poll), 1024)
