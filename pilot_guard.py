"""Apply the single-address-space constraint before running a training entry point."""

import ctypes
import errno
import json
import os
from pathlib import Path
import platform
import resource
import runpy
import sys
import threading


def restrict_to_threads():
    """Allow pthreads; forbid new address spaces and unbounded anonymous file stores."""
    if platform.machine() != "x86_64":
        raise RuntimeError("This seccomp program requires the Linux x86-64 syscall table")
    from ctypes import c_ubyte, c_uint, c_ushort, POINTER, Structure

    class Filter(Structure):
        _fields_ = [("code", c_ushort), ("jt", c_ubyte), ("jf", c_ubyte), ("k", c_uint)]

    class Program(Structure):
        _fields_ = [("length", c_ushort), ("filters", POINTER(Filter))]

    load, equal, at_least, bits, ret = 0x20, 0x15, 0x35, 0x45, 0x06
    allow, kill, fail = 0x7fff0000, 0x80000000, 0x00050000
    rules = [
        (load, 0, 0, 4), (equal, 1, 0, 0xc000003e), (ret, 0, 0, kill),
        (load, 0, 0, 0), (at_least, 0, 1, 0x40000000), (ret, 0, 0, kill),
        # glibc retries pthread creation using clone when clone3 returns ENOSYS.
        (equal, 0, 1, 435), (ret, 0, 0, fail | errno.ENOSYS),
    ]
    # fork, vfork, setaffinity, memfd_create, shmget, userfaultfd, io_uring_setup
    for syscall in (57, 58, 203, 319, 29, 323, 425):
        rules += [(equal, 0, 1, syscall), (ret, 0, 0, fail | errno.EPERM)]
    rules += [
        (equal, 0, 3, 56), (load, 0, 0, 16),
        (bits, 1, 0, 0x10000), (ret, 0, 0, fail | errno.EPERM), (ret, 0, 0, allow),
    ]
    filters = (Filter * len(rules))(*[Filter(*args) for args in rules])
    program = Program(len(rules), filters)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(22, 2, ctypes.byref(program), 0, 0):
        raise OSError(ctypes.get_errno(), "seccomp installation failed")


def main():
    address_space = int(os.environ["PILOT_AS_BYTES"])
    cpu_seconds = int(os.environ["PILOT_CPU_SECONDS"])
    pid_limit = int(os.environ["PILOT_MAX_THREADS"])
    for kind, limit in ((resource.RLIMIT_AS, address_space), (resource.RLIMIT_CPU, cpu_seconds),
                        (resource.RLIMIT_NPROC, pid_limit)):
        resource.setrlimit(kind, (limit, limit))
    cpus = sorted(os.sched_getaffinity(0))[:int(os.environ["PILOT_CPU_CORES"])]
    os.sched_setaffinity(0, cpus)
    scratch = os.statvfs("/scratch")
    if (scratch.f_blocks * scratch.f_frsize > int(os.environ["PILOT_DISK_BYTES"])
            or scratch.f_files > int(os.environ["PILOT_MAX_FILES"])):
        raise RuntimeError("Scratch filesystem exceeds its byte or inode budget")
    # Set the filter before importing third-party code or starting helper threads.
    if len(list(Path("/proc/self/task").iterdir())) != 1:
        raise RuntimeError("Single-threaded process required for seccomp initialization")
    restrict_to_threads()
    try:
        child = os.fork()
    except PermissionError:
        pass
    else:
        if child == 0:
            os._exit(1)
        os.waitpid(child, 0)
        raise RuntimeError("Fork guard did not take effect")
    thread = threading.Thread(target=lambda: None)
    thread.start()
    thread.join()
    import torch
    expected = os.environ["EXPECTED_GPU_UUID"].lower().removeprefix("gpu-")
    actual = str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
    if torch.cuda.device_count() != 1 or actual != expected:
        raise RuntimeError("GPU UUID or visible-device count mismatch")
    print(json.dumps({"guard": "ready", "gpu_uuid": actual, "cpus": cpus,
                      "address_space_bytes": address_space, "cpu_seconds": cpu_seconds,
                      "disk_bytes": scratch.f_blocks * scratch.f_frsize, "inodes": scratch.f_files}),
          flush=True)
    script = Path(sys.argv[1]).resolve(strict=True)
    if not script.is_relative_to("/code") or script.suffix != ".py":
        raise ValueError("Entry point must be a Python file in the read-only /code mount")
    sys.argv = sys.argv[1:]
    sys.path.insert(0, "/code")
    os.chdir("/scratch")
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
