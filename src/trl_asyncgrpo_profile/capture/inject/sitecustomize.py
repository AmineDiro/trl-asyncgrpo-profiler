# Put on PYTHONPATH by `agprof exec`: every Python process of the wrapped command (vLLM's API servers and engines)
# lets a same-user py-spy attach. Then hands over to the sitecustomize this one shadows, if any.
import ctypes
import importlib.util
import os
import sys


def _allow_ptrace():
    try:
        ctypes.CDLL(None, use_errno=True).prctl(0x59616D61, ctypes.c_ulong(0xFFFFFFFFFFFFFFFF), 0, 0, 0)
    except Exception:
        pass


_allow_ptrace()
os.register_at_fork(after_in_child=_allow_ptrace)

_here = os.path.dirname(os.path.abspath(__file__))
for _p in sys.path:
    if _p and os.path.abspath(_p) != _here and os.path.exists(os.path.join(_p, "sitecustomize.py")):
        _spec = importlib.util.spec_from_file_location("_agprof_user_sitecustomize", os.path.join(_p, "sitecustomize.py"))
        _spec.loader.exec_module(importlib.util.module_from_spec(_spec))
        break
