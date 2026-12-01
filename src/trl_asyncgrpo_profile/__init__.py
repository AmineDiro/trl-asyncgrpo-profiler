"""Profile a TRL AsyncGRPOTrainer run: `with profile(trainer, "profiles/my-run"): trainer.train()`."""

__version__ = "0.1.0"
__all__ = ["Steps", "profile"]


def __getattr__(name):
    # The capture code imports torch and transformers. Loading it only when asked keeps `agprof ls`, `view`, `push`
    # and the rest usable, and fast, on a machine with no ML stack.
    if name in __all__:
        from .capture import context

        return getattr(context, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
