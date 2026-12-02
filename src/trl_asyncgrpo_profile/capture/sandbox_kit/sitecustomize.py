# agprof: put on PYTHONPATH for the agent run only. Logs each subprocess the first Python process (the agent) starts,
# through public `subprocess.Popen` methods only: `s pid ppid t0 name` once `__init__` has started it, and
# `e pid t1 rc utime stime` the first time `wait` or `poll` (which `communicate`, `run` and `with Popen` go through)
# sees its return code. CPU is the RUSAGE_CHILDREN delta over the call that reaped it, written only when that child was
# the one Popen child alive (else `-`: the poller's process row has it); a Popen whose returncode is set or that is gone
# (reaped by asyncio's child watcher, never waited) no longer counts as alive. Takes its own directory out of PYTHONPATH
# at once, so no child loads it; does nothing in a forked copy of the agent; runs the sitecustomize it shadows; never
# raises.
try:
    import functools
    import os
    import resource
    import subprocess
    import threading
    import time
    import weakref

    _HERE = os.path.dirname(os.path.abspath(__file__))
    _LOG = os.path.join(os.path.dirname(_HERE), "py.log")
    _PID = os.getpid()
    _ARGS = os.environ.get("AGPROF_SANDBOX_ARGS") == "1"
    _OK = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._+-")
    _live = {}  # pid -> weakref to its Popen, started and not yet seen ended
    _lock = threading.Lock()

    _rest = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if not p or os.path.abspath(p) != _HERE]
    if _rest not in ([], [""]):
        os.environ["PYTHONPATH"] = os.pathsep.join(_rest)
    else:
        os.environ.pop("PYTHONPATH", None)

    def _write(text):
        try:
            fd = os.open(_LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o666)
            try:
                os.write(fd, text.encode("ascii", "replace"))  # one write: lines of threads never interleave
            finally:
                os.close(fd)
        except Exception:
            pass

    _init, _wait, _poll = subprocess.Popen.__init__, subprocess.Popen.wait, subprocess.Popen.poll

    @functools.wraps(_init)
    def __init__(self, args, *a, **kw):
        t0 = time.time()
        _init(self, args, *a, **kw)
        if os.getpid() != _PID:
            return
        try:
            args = self.args
            one = isinstance(args, (str, bytes, os.PathLike))
            cmd = os.fsdecode(args if one else (list(args) or [""])[0])
            if kw.get("shell", a[7] if len(a) > 7 else False):  # first word of the shell string
                cmd = (cmd.split(None, 1) or [""])[0]
            name = os.path.basename(cmd)[:32]
            if not name or not set(name) <= _OK:
                name = "?"
            line = f"s {self.pid} {_PID} {t0:.6f} {name}\n"
            if _ARGS:
                text = (os.fsdecode(args) if one else " ".join(os.fsdecode(x) for x in args))[:120]
                line += f"a {self.pid} " + "".join(c if " " <= c <= "~" else " " for c in text) + "\n"
            with _lock:
                _live[self.pid] = weakref.ref(self)
            _write(line)
        except Exception:
            pass

    def _ended(self, call, *a, **kw):
        if os.getpid() != _PID or self.returncode is not None:
            return call(self, *a, **kw)
        try:
            ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
            alone = True
            for pid, ref in list(_live.items()):
                other = ref()
                if other is None or other.returncode is not None:  # ended without our wait or poll seeing it
                    _live.pop(pid, None)
                elif other is not self:
                    alone = False
        except Exception:
            ru0 = None
        out = call(self, *a, **kw)
        try:
            if self.returncode is not None and ru0 is not None:
                t1 = time.time()
                ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
                with _lock:
                    known = self.pid in _live
                    _live.pop(self.pid, None)
                if known:
                    cpu = f"{ru1.ru_utime - ru0.ru_utime:.6f} {ru1.ru_stime - ru0.ru_stime:.6f}" if alone else "- -"
                    _write(f"e {self.pid} {t1:.6f} {self.returncode} {cpu}\n")
        except Exception:
            pass
        return out

    @functools.wraps(_wait)
    def wait(self, *a, **kw):
        return _ended(self, _wait, *a, **kw)

    @functools.wraps(_poll)
    def poll(self, *a, **kw):
        return _ended(self, _poll, *a, **kw)

    subprocess.Popen.__init__, subprocess.Popen.wait, subprocess.Popen.poll = __init__, wait, poll
except Exception:
    pass

try:  # the sitecustomize this one shadows (the image's own), as Python would have run it
    import importlib.util as _ilu
    import os as _os
    import sys as _sys

    _here = _os.path.dirname(_os.path.abspath(__file__))
    for _p in _sys.path:
        _f = _os.path.join(_p, "sitecustomize.py")
        if _p and _os.path.abspath(_p) != _here and _os.path.isfile(_f):
            _spec = _ilu.spec_from_file_location("_agprof_image_sitecustomize", _f)
            _spec.loader.exec_module(_ilu.module_from_spec(_spec))
            break
except Exception:
    pass
