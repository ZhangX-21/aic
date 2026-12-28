"""Opt-in, offline EB schedule decisions. No benchmarking on an inference stream."""
import json
from functools import lru_cache
from pathlib import Path


def workload(device, cuda, name, layouts, scalar, page):
    return json.dumps([device, cuda, name, layouts, scalar, page], separators=(",", ":"))


@lru_cache(maxsize=8)
def _load(text):
    policy = json.loads(text)
    if policy.get("version") != 1 or not isinstance(policy.get("decisions"), dict):
        raise ValueError("expected an EB indexer policy v1")
    return policy["decisions"]


def select(path, key):
    """An unmeasured or rejected workload preserves the entire original model call."""
    value = _load(Path(path).read_text()).get(key)
    if value is not None and (type(value) is not int or value not in (1, 2, 4, 8)):
        raise ValueError("invalid indexer warp count")
    return value
