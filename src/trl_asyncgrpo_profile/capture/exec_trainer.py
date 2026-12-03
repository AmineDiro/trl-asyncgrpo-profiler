"""
`agprof exec --out OUT -- python train.py`: profile every `transformers.Trainer` of the process with no change to the
script. Standard library only until a trainer trains: the injected sitecustomize imports this in every Python process.

When `transformers.trainer` is imported, `Trainer.__init__` is wrapped so that each trainer (subclasses included) gets
its `train` replaced on the instance by one that runs inside `profile(trainer, OUT, ...)`. Not a callback: TRL's
AsyncGRPOTrainer starts its rollout child in its own `on_train_begin` and reads the rollout queue in
`get_train_dataloader` before that, so the profiler has to be in place when `train()` is called.

Options come from the environment (set by `agprof exec` flags or by hand): AGPROF_PYSPY_STEPS=S:E,
AGPROF_KERNEL_STEPS=S:E, AGPROF_META='{"k": "v"}'.
"""

import importlib.util
import json
import os
import sys


def _say(msg):
    sys.stderr.write(f"agprof: {msg}\n")


def _steps(var):
    v = os.environ.get(var)
    if not v:
        return None
    from .context import Steps

    a, b = v.split(":")
    return Steps(int(a), int(b))


def _profiled_train(trainer, train, out):
    def profiled_train(*args, **kwargs):
        from . import context

        if context._ACTIVE[0]:
            _say(f"{type(trainer).__name__}.train() already runs inside profile(): `agprof exec --out` leaves it alone")
            return train(*args, **kwargs)
        try:
            cm = context.profile(trainer, out, pyspy=_steps("AGPROF_PYSPY_STEPS"), kernels=_steps("AGPROF_KERNEL_STEPS"),
                                 meta=json.loads(os.environ.get("AGPROF_META") or "{}"))  # fmt: skip
            cfg = cm.__enter__()
        except Exception as e:  # noqa: BLE001
            _say(f"{type(trainer).__name__}.train() is not profiled ({e!r})")
            return train(*args, **kwargs)
        _say(f"profiling {type(trainer).__name__}.train() into {cfg.out}")
        try:
            return train(*args, **kwargs)
        finally:
            try:
                cm.__exit__(None, None, None)
            except Exception as e:  # noqa: BLE001
                _say(f"closing the capture failed ({e!r})")

    return profiled_train


def _patch(module, out):
    cls = module.Trainer
    orig_init = cls.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        try:
            self.train = _profiled_train(self, self.train, out)  # the subclass's own train(), if it has one
        except Exception as e:  # noqa: BLE001
            _say(f"{type(self).__name__} is not profiled ({e!r})")

    cls.__init__ = __init__


class _Loader:
    def __init__(self, loader, out):
        self._loader, self._out = loader, out

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        try:
            _patch(module, self._out)
        except Exception as e:  # noqa: BLE001
            _say(f"trainers are not profiled in this process ({e!r})")

    def __getattr__(self, attr):
        return getattr(self._loader, attr)


class _Finder:
    def __init__(self, out):
        self.out, self.busy = out, False

    def find_spec(self, name, path=None, target=None):
        if name != "transformers.trainer" or self.busy:
            return None
        self.busy = True
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self.busy = False
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return None
        spec.loader = _Loader(spec.loader, self.out)
        return spec


def install(out):
    """Wrap `Trainer.__init__` now if transformers' trainer is already imported, else when it is."""
    if "transformers.trainer" in sys.modules:
        _patch(sys.modules["transformers.trainer"], out)
    else:
        sys.meta_path.insert(0, _Finder(out))
