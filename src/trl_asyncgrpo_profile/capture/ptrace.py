"""Let any same-user process ptrace this one, so py-spy can attach under Yama ptrace_scope=1 (parent-only by default)."""
import ctypes
import os

PR_SET_PTRACER = 0x59616D61
_registered = False


def allow_ptrace():
    global _registered
    try:
        ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PTRACER, ctypes.c_ulong(0xFFFFFFFFFFFFFFFF), 0, 0, 0)
    except Exception:
        return
    if not _registered:  # the exception does not survive a fork
        os.register_at_fork(after_in_child=allow_ptrace)
        _registered = True
