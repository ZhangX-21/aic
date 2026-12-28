"""Small host-side agreement for same-host TP4 eager calls."""
import ctypes as ct
import mmap
import os
import struct
import tempfile
import time
import weakref

import torch
import torch.distributed as dist


# A single rendezvous per process group, including across different workspaces.
_groups = weakref.WeakKeyDictionary()
_signature = struct.Struct("=9q")
_stride = 128


# A single atomic word counts arrivals across rounds. The high bit freezes
# the count on timeout, so a late arrival cannot complete an aborted round.
_ABORT = 1 << 63
_ACQUIRE = 2
_ACQ_REL = 4


class HostVote:
    def __init__(self, page, rank, timeout):
        self.page = page
        self.timeout = timeout
        self.epoch = 0
        self.counter = ct.addressof(ct.c_char.from_buffer(page)) + 4088
        lib = ct.PyDLL("libatomic.so.1")
        self.load = getattr(lib, "__atomic_load_8")
        self.load.argtypes = ct.c_void_p, ct.c_int
        self.load.restype = ct.c_uint64
        self.cas = getattr(lib, "__atomic_compare_exchange_8")
        self.cas.argtypes = (ct.c_void_p, ct.POINTER(ct.c_uint64), ct.c_uint64,
                             ct.c_bool, ct.c_int, ct.c_int)
        self.cas.restype = ct.c_bool
        self.slots = []
        for start in (0, 4 * _stride):
            offsets = tuple(range(start, start + 4 * _stride, _stride))
            own = offsets[rank]
            self.slots.append((own, tuple(i for i in offsets if i != own)))

    def agree(self, signature):
        # No rank can publish n+2 until every rank has read round n.
        data = _signature.pack(*signature)
        count = ct.c_uint64(self.load(self.counter, _ACQUIRE))
        if count.value & _ABORT:
            raise RuntimeError("TP4 push vote aborted")
        self.epoch += 1
        start, peers = self.slots[self.epoch & 1]
        self.page[start:start + _signature.size] = data
        self._arrive(count)
        self._wait(4 * self.epoch)
        return all(self.page[i:i + _signature.size] == data for i in peers)

    def _arrive(self, count):
        # Chain release/acquire across all writers before reading peer data.
        while not count.value & _ABORT:
            if self.cas(self.counter, ct.byref(count), count.value + 1, False, _ACQ_REL, _ACQUIRE):
                return
        raise RuntimeError("TP4 push vote aborted")

    def _wait(self, target):
        deadline = time.monotonic() + self.timeout
        spins = 0
        while True:
            count = self.load(self.counter, _ACQUIRE)
            # A faster peer may already have timed out in the next round.
            if (count & ~_ABORT) >= target:
                return
            if count & _ABORT:
                raise RuntimeError("TP4 push vote aborted")
            if time.monotonic() > deadline:
                # Compete with the final arrival on the same atomic word.
                # If it won, recheck completion instead of aborting peers.
                expected = ct.c_uint64(count)
                if self.cas(self.counter, ct.byref(expected), count | _ABORT, False, _ACQ_REL, _ACQUIRE):
                    raise RuntimeError("TP4 push vote timed out")
                continue
            spins += 1
            if spins > 100:
                time.sleep(0.0001)


def group_vote(group, device):
    """Map a private, unnamed page where possible, otherwise keep NCCL."""
    if group in _groups:
        return _groups[group]
    rank = dist.get_rank(group)
    file = None
    vote = None
    # Only use a shared file if all ranks can open the same inode. Keep
    # rank zero's descriptor alive until all other mappings are complete.
    try:
        info = (0, 0, 0, 0)
        if rank == 0:
            try:
                file = tempfile.TemporaryFile(dir="/dev/shm")
                os.posix_fallocate(file.fileno(), 0, 4096)
                stat = os.fstat(file.fileno())
                info = (os.getpid(), file.fileno(), stat.st_dev, stat.st_ino)
            except (OSError, AttributeError):
                pass
        token = torch.tensor(info, device=device)
        dist.broadcast(token, src=dist.get_global_rank(group, 0), group=group)
        pid, fd, dev, ino = token.tolist()
        if pid:
            try:
                with open(f"/proc/{pid}/fd/{fd}", "r+b") as shared:
                    stat = os.fstat(shared.fileno())
                    if (stat.st_dev, stat.st_ino) == (dev, ino):
                        page = mmap.mmap(shared.fileno(), 4096)
                        timeout = group._get_backend(device).options._timeout
                        vote = HostVote(page, rank, timeout.total_seconds())
            except (OSError, ValueError, AttributeError):
                pass
        ok = torch.tensor(int(vote is not None), device=device)
        dist.all_reduce(ok, group=group)
        if ok.item() != 4:
            vote = None
    finally:
        if file is not None:
            file.close()
    _groups[group] = vote
    return vote
