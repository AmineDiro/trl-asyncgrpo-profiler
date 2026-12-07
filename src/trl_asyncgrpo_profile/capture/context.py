"""`profile()`: the context that hooks one `AsyncGRPOTrainer` and captures the run into a directory."""

import contextlib
import dataclasses
import functools
import glob
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass

from . import loop_hooks, trainer_hooks
from .compat import TRAINER_NAMES, WEIGHT_TRANSFER_NAMES, probe
from .ptrace import allow_ptrace
from .spanlog import SpanLog, claim_dir


logger = logging.getLogger("trl_asyncgrpo_profile")


@dataclass(frozen=True)
class Steps:
    """Optimizer steps `first` to `last - 1`."""

    first: int
    last: int


@dataclass(frozen=True)
class CaptureConfig:  # picklable: it travels to the spawned rollout child
    out: str
    cuda_sync: bool = True
    pyspy: Steps | None = None
    kernels: Steps | None = None
    auto: tuple = ()  # automatic capture layers on in the rollout child (see capture/auto.py)
    vllm_url: str | None = None


def _json_default(v):
    return str(v)


def _capture_meta(trainer, cfg, name, vllm_url, status, notes, meta):
    import torch
    import transformers

    trl = sys.modules.get("trl")  # None for a plain transformers Trainer

    args = trainer.args
    defaults = {
        f.name: f.default if f.default is not dataclasses.MISSING else f.default_factory()
        for f in dataclasses.fields(type(args))
        if f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING
    }
    non_default = {k: v for k, v in args.to_dict().items() if k in defaults and defaults[k] != v and k != "output_dir"}
    versions = {"trl": os.environ.get("AGPROF_TRL_VERSION") or getattr(trl, "__version__", None), "torch": torch.__version__,
                "cuda": torch.version.cuda, "transformers": transformers.__version__}  # fmt: skip
    if trl is not None:
        sha_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(trl.__file__))), "TRL_SHA")
        if "AGPROF_TRL_VERSION" not in os.environ and os.path.exists(sha_file):
            versions["trl"] = open(sha_file).read().strip()
        if versions["trl"] == "unknown":  # TRL imported from a checkout on PYTHONPATH, not installed: name its commit
            try:
                git = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(trl.__file__)), "rev-parse", "--short=9", "HEAD"],
                                     capture_output=True, text=True, timeout=10)  # fmt: skip
                versions["trl"] = git.stdout.strip() or "unknown"
            except (OSError, subprocess.SubprocessError):
                pass
    try:
        from importlib.metadata import version

        versions["vllm"] = version("vllm")
    except Exception:
        versions["vllm"] = None
    out = {
        "format": 1,
        "name": name,
        "t_enter_unix": time.time(),
        "model": getattr(trainer.model.config, "_name_or_path", None),
        "dataset": None,
        "vllm_url": vllm_url,
        "notes": list(notes or []),
        "hooks": status,
        "collectors": {
            "cuda_sync": cfg.cuda_sync,
            "pyspy": dataclasses.asdict(cfg.pyspy) if cfg.pyspy else None,
            "kernels": dataclasses.asdict(cfg.kernels) if cfg.kernels else None,
        },
        "job": {"cpus": len(os.sched_getaffinity(0)), "job_id": os.environ.get("SLURM_JOB_ID")},
        # the fields below keep the names the builder has always read from train_meta.json
        "config_non_default": non_default,
        "token_budget": getattr(args, "token_budget", None),
        "max_concurrent_rollouts": getattr(args, "max_concurrent_rollouts", None),
        "score_centering": getattr(args, "score_centering", None),
        "num_sampler_logprobs": getattr(args, "num_sampler_logprobs", None),
        "weight_sync_steps": getattr(args, "weight_sync_steps", None),
        "versions": versions,
        "world_size": trainer.accelerator.num_processes,
        "fsdp": str(trainer.accelerator.distributed_type),
        "fsdp_version": getattr(getattr(trainer.accelerator.state, "fsdp_plugin", None), "fsdp_version", None),
        "mixed_precision": trainer.accelerator.mixed_precision,
    }
    if torch.cuda.is_available():
        out["gpu"] = torch.cuda.get_device_name(0)
        out["gpu_mem_total_gb"] = torch.cuda.get_device_properties(0).total_memory / 2**30
    out.update(meta or {})
    return out


DEFAULT_TOOL_FRAMES = ["_execute_tool_calls"]
_ENTERED = [0]  # profile() calls in this process: the second run of one script gets a run id of its own
_ACTIVE = [0]  # profile() blocks open in this process: `agprof exec --out` does not profile a train() inside one


def _process_id(pid):
    """A pid with its start time, so a reused pid is not taken for the same process."""
    try:
        return f"{pid}-{open(f'/proc/{pid}/stat').read().rsplit(')', 1)[1].split()[19]}"
    except Exception:
        return str(pid)


def _wait_for(paths, timeout):
    end = time.time() + timeout
    while time.time() < end and not all(os.path.exists(p) for p in paths):
        time.sleep(0.2)


@contextlib.contextmanager
def profile(trainer, out, *, vllm_url=None, pyspy=None, kernels=None, cuda_sync=True, sidecar=True, build=True,
            name=None, notes=None, meta=None, pyspy_bin=None, tool_frames=None, auto=True):  # fmt: skip
    """
    Capture everything `trainer.train()` does inside the block into the directory `out`, then build `<out>.agprof`.

    `auto`: automatic capture of what rollouts do between generation requests (thread-pool calls, waits on asyncio
    locks and semaphores, HTTP calls to other hosts, subprocesses, reward functions and environments, event-loop lag),
    with no change to the user's code. True (default) turns on the layers that have run under TRL: threads, waits, lag,
    and sandbox (which does nothing unless Harbor, OpenEnv or harbor_env is imported). http, subprocess, tasks and wrap
    are opt-in by name: pass the list of layers wanted. False turns everything off. An unknown name raises.

    `tool_frames`: substrings of stack frames that belong to tool code (module or function names), used by the viewer to
    filter the rollout worker's CPU stacks down to what tools do.

    Enter it after the trainer is built and before `train()`. Under `accelerate launch` every rank enters it; rank 0
    also owns the telemetry sidecar and the build.
    """
    from .auto import resolve_layers

    layers = resolve_layers(auto)
    rank = trainer.accelerator.process_index
    main = trainer.accelerator.is_main_process
    worker = getattr(trainer, "rollout_worker", None)
    if main and worker is not None and getattr(worker, "_process", None) is not None:
        raise RuntimeError("profile() must be entered before trainer.train(): the rollout child has already started")
    asked = os.path.abspath(out)
    # A directory that already holds the capture of another run (a second run, a requeued job) is never reused and never an
    # error: the run is captured next to it. All ranks of one launch on one node agree on the directory through the
    # run id (the launcher's pid; multi-node capture is not supported).
    multi = trainer.accelerator.num_processes > 1
    _ENTERED[0] += 1
    out = claim_dir(asked, f"{os.uname().nodename}-{_process_id(os.getppid() if multi else os.getpid())}-{_ENTERED[0]}")
    if main and out != asked:
        logger.warning(f"trl-asyncgrpo-profile: {asked} already holds a capture; this run is captured into {out}")
    cfg = CaptureConfig(out=out, cuda_sync=cuda_sync, pyspy=pyspy, kernels=kernels, auto=layers,
                        vllm_url=vllm_url or getattr(trainer.args, "vllm_server_base_url", None))

    status = probe(trainer, TRAINER_NAMES)
    # Another Trainer (SFT, plain transformers) has no rollout queue, weight sync or rollout loop: those hooks are off
    # with no warning
    agt = sys.modules.get("trl.trainer.async_grpo_trainer")
    is_async = agt is not None and isinstance(trainer, agt.AsyncGRPOTrainer)
    wt = getattr(trainer, "weight_transfer", None)
    for hook, method in WEIGHT_TRANSFER_NAMES.items():
        status[hook] = "off: no weight transfer on this rank" if wt is None else "ok" if hasattr(wt, method) else f"missing: weight_transfer.{method}"
    for hook, state in status.items():
        if state.startswith("missing") and is_async:
            logger.warning(f"trl-asyncgrpo-profile: hook '{hook}' is off ({state})")

    allow_ptrace()
    log = SpanLog(out, f"trainer_r{rank}")
    log.rec("hooks", status=status)
    undo = []
    side = None
    try:
        trainer_hooks.attach(trainer, log, cfg, status, undo)
        if main:
            if worker is not None and hasattr(worker, "_loop_cls"):
                # The child is spawned in on_train_begin and calls loop_cls(**kwargs): any picklable callable works. The
                # user's own loop class stays the base of the profiled one.
                user_loop_cls = worker._loop_cls
                worker._loop_cls = functools.partial(loop_hooks.build_profiled_loop, user_loop_cls, cfg)
                undo.append(lambda: setattr(worker, "_loop_cls", user_loop_cls))
                status["rollout_loop"] = "ok"
            else:
                status["rollout_loop"] = "missing: rollout_worker._loop_cls"
                if is_async:
                    logger.warning("trl-asyncgrpo-profile: the rollout loop is not profiled (rollout_worker._loop_cls not found)")
            vllm_url = cfg.vllm_url
            with open(os.path.join(out, "capture.json"), "w") as f:
                meta = {**(meta or {}), "tool_frames": [*DEFAULT_TOOL_FRAMES, *(tool_frames or [])]}
                json.dump(_capture_meta(trainer, cfg, name or os.path.basename(out), vllm_url, status, notes, meta), f,
                          indent=1, default=_json_default)  # fmt: skip
            for stale in ("stop", "end.json", "pyspy_go", "pyspy_stop"):
                if os.path.exists(os.path.join(out, stale)):
                    os.remove(os.path.join(out, stale))
            if sidecar:
                cmd = [sys.executable, "-m", "trl_asyncgrpo_profile.capture.sidecar", "--out", out, "--parent", str(os.getpid())]
                if vllm_url:
                    cmd += ["--vllm-url", vllm_url]
                if pyspy_bin or os.environ.get("AGPROF_PYSPY"):
                    cmd += ["--pyspy-bin", pyspy_bin or os.environ["AGPROF_PYSPY"]]
                env = {k: v for k, v in os.environ.items() if k not in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")}
                env["CUDA_VISIBLE_DEVICES"] = ""  # NVML still sees the GPUs; the sidecar must never create a CUDA context
                side = subprocess.Popen(cmd, env=env, start_new_session=True,
                                        stdout=open(os.path.join(out, "sidecar.log"), "w"), stderr=subprocess.STDOUT)  # fmt: skip
    except BaseException:
        # nothing stays attached to a trainer whose capture could not start
        for fn in reversed(undo):
            try:
                fn()
            except Exception:
                pass
        log.close()
        raise
    _ACTIVE[0] += 1
    try:
        yield cfg
    finally:
        _ACTIVE[0] -= 1
        for fn in reversed(undo):
            try:
                fn()
            except Exception:
                log.errors += 1
        log.close()
        open(os.path.join(out, f"trainer_r{rank}.done"), "w").close()
        if main:
            if side is not None:
                open(os.path.join(out, "stop"), "w").close()  # the sidecar stops py-spy, flushes and exits
                try:
                    side.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    side.kill()
            # the other ranks and the rollout child close their own logs; give them a moment before building
            done = [os.path.join(out, f"trainer_r{r}.done") for r in range(trainer.accelerator.num_processes)]
            if glob.glob(os.path.join(out, "rollout.jsonl")):
                done.append(os.path.join(out, "rollout.done"))
            done += [f[:-6] + ".done" for f in glob.glob(os.path.join(out, "rollout_w*.jsonl"))]  # session worker processes
            _wait_for(done, timeout=15)
            with open(os.path.join(out, "end.json"), "w") as f:
                json.dump({"t_unix": time.time()}, f)
            if build:
                # a separate process: parsing the torch.profiler trace takes memory this process should not keep
                r = subprocess.run([sys.executable, "-m", "trl_asyncgrpo_profile.cli", "build", out],
                                   stdout=open(os.path.join(out, "build.log"), "w"), stderr=subprocess.STDOUT)  # fmt: skip
                if r.returncode != 0:
                    logger.warning(f"trl-asyncgrpo-profile: bundle build failed, see {out}/build.log; rerun `agprof build {out}`")
                else:
                    logger.warning(f"trl-asyncgrpo-profile: wrote {out}.agprof")
