# PSEUDOCODE. capture/context.py: the public entry point.
import contextlib, functools, os, subprocess, sys, time
from dataclasses import dataclass


@dataclass(frozen=True)
class Steps:
    first: int
    last: int  # exclusive


@dataclass
class CaptureConfig:  # picklable: it travels to the spawned rollout child
    out: str
    cuda_sync: bool = True
    pyspy: Steps | None = None
    kernels: Steps | None = None
    diag: bool = False


@contextlib.contextmanager
def profile(trainer, out, *, vllm_url=None, pyspy=None, kernels=None, cuda_sync=True, diag=False,
            sidecar=True, build=True, name=None, notes=None):
    cfg = CaptureConfig(out=os.path.abspath(out), cuda_sync=cuda_sync, pyspy=pyspy, kernels=kernels, diag=diag)
    rank, main = trainer.accelerator.process_index, trainer.accelerator.is_main_process
    os.makedirs(cfg.out, exist_ok=True)

    worker = trainer.rollout_worker  # None on ranks other than 0
    if main and worker.is_running():
        raise RuntimeError("profile() must be entered before trainer.train(): the rollout child has already started")

    status = compat.probe(trainer)            # {hook name: "ok" | "missing: <TRL name>"}; never raises
    allow_ptrace()                            # prctl(PR_SET_PTRACER, ANY) so py-spy can attach to this rank
    log = SpanLog(cfg.out, lane=f"trainer_r{rank}")
    undo = trainer_hooks.attach(trainer, log, cfg, status)   # list of (obj, attr, original)

    side = None
    if main:
        # The child is spawned in on_train_begin and calls loop_cls(**kwargs). Any picklable callable works, so hand
        # it a partial of a module-level function. The user's own loop_cls is kept as the base class.
        user_loop_cls = worker._loop_cls
        worker._loop_cls = functools.partial(loop_hooks.build_profiled_loop, user_loop_cls, cfg)
        undo.append((worker, "_loop_cls", user_loop_cls))

        write_json(f"{cfg.out}/capture.json", {
            "name": name or os.path.basename(cfg.out), "t0_unix": time.time(), "notes": notes,
            "config": non_default_fields(trainer.args), "versions": versions(), "gpus": gpus_of(trainer),
            "hooks": status, "collectors": collectors_of(cfg, vllm_url),
        })
        if sidecar:
            side = subprocess.Popen(
                [sys.executable, "-m", "trl_asyncgrpo_profile.capture.sidecar", "--out", cfg.out,
                 "--parent", str(os.getpid()), "--vllm-url", vllm_url or trainer.args.vllm_server_base_url,
                 *sidecar_flags(cfg)],
                start_new_session=True,       # its own signals; it exits by itself when --parent disappears
            )
    try:
        yield Capture(cfg, status)
    finally:
        for obj, attr, original in reversed(undo):
            setattr(obj, attr, original)
        log.close()                           # writes the overhead record
        if main:
            if side is not None:
                touch(f"{cfg.out}/stop")      # sidecar finishes py-spy, flushes, exits
                wait_or_kill(side, timeout=60)
            write_json(f"{cfg.out}/end.json", {"t_unix": time.time()})
            if build:
                try:
                    build_bundle(cfg.out, cfg.out + ".agprof")
                except Exception as e:        # the capture dir is intact; `agprof build` can be rerun
                    warn(f"bundle build failed ({e!r}); run `agprof build {cfg.out}`")
