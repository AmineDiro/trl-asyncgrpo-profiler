# PSEUDOCODE. capture/spanlog.py, capture/compat.py, capture/trainer_hooks.py, capture/loop_hooks.py
import contextvars, itertools, json, os, threading, time


# ---------------------------------------------------------------------------------------------------------- spanlog
class SpanLog:
    """Append-only JSONL, one writer per file. Times itself so the logging cost is in the bundle."""

    def __init__(self, out, lane):
        self.lane, self.cost_s, self.n, self.errors = lane, 0.0, 0, 0
        self._f = open_rotating(f"{out}/{lane}.jsonl", max_bytes=64 << 20, buffering=1 << 16)
        self._lock, self._last_flush = threading.Lock(), time.time()
        self.rec("pid", pid=os.getpid(), ppid=os.getppid())

    def rec(self, kind, **fields):
        c0 = time.perf_counter()
        line = json.dumps({"k": kind, **fields}, default=clean)   # NaN/inf -> null, tensors -> numbers
        with self._lock:
            self._f.write(line + "\n"); self.n += 1
            if time.time() - self._last_flush > 2.0:
                self._f.flush(); self._last_flush = time.time()
            self.cost_s += time.perf_counter() - c0

    def span(self, name, t0, t1, step=None, **attrs):
        self.rec("span", lane=self.lane, name=name, t0=t0, t1=t1, step=step, attrs=attrs or None)

    def close(self):
        self.rec("overhead", cost_s=self.cost_s, records=self.n, hook_errors=self.errors)
        self._f.close()


# ----------------------------------------------------------------------------------------------------------- compat
# The only place that names TRL internals. hook -> the attribute path it needs.
TRAINER_NAMES = {
    "wait_data": "get_batch_samples", "forward": "compute_loss", "backward": "accelerator.backward",
    "clip": "_clip_grad_norm", "collate": "data_collator.torch_call", "log": "log",
    "sync_pause": "weight_transfer.pause", "sync_transfer": "weight_transfer.send_weights",
    "sync_resume": "weight_transfer.resume", "queue": "train_dataset.queue",
}
LOOP_NAMES = {
    "requests": "generate_one_turn", "score": "_score_group", "backpressure": "_push_metrics",
    "gauges": ["rollout_buffer", "_concurrency", "_groups_to_score", "_kv_cap", "_rollouts_unqueued",
               "_produced_tokens", "_token_allowance", "_tokens_per_rollout", "model_version"],
}

def probe(trainer):
    return {hook: ("ok" if resolves(trainer, path) else f"missing: {path}") for hook, path in TRAINER_NAMES.items()}


# ---------------------------------------------------------------------------------------------------- trainer hooks
def timed(log, name, fn, step_of, sync=None):
    """Wrap fn so each call writes one span. The wrapped call always runs; a logging error is only counted."""
    def wrapper(*a, **kw):
        t0 = time.time()
        out = fn(*a, **kw)
        try:
            if sync: sync()                       # torch.cuda.synchronize() when cfg.cuda_sync
            log.span(name, t0, time.time(), step=step_of())
        except Exception:
            log.errors += 1
        return out
    return wrapper

def attach(trainer, log, cfg, status):
    undo = []
    def wrap(obj, attr, name, step_of, sync=None):
        if status.get(name) != "ok": return
        original = getattr(obj, attr)
        setattr(obj, attr, timed(log, name, original, step_of, sync))
        undo.append((obj, attr, original))

    next_step = lambda: trainer.state.global_step + 1
    this_step = lambda: trainer.state.global_step
    sync = cuda_synchronize if cfg.cuda_sync else None

    wrap(trainer, "compute_loss", "forward", next_step, sync)
    wrap(trainer.accelerator, "backward", "backward", next_step, sync)
    wrap(trainer, "_clip_grad_norm", "clip", next_step, sync)
    wrap(trainer.data_collator, "torch_call", "collate", next_step)
    for method, name in (("pause", "sync_pause"), ("send_weights", "sync_transfer"), ("resume", "sync_resume")):
        if trainer.weight_transfer is not None:
            wrap(trainer.weight_transfer, method, name, this_step)

    # wait_data and sample fates: proxy the queue the dataset reads from (rank 0 only)
    if trainer.accelerator.is_main_process and status["queue"] == "ok":
        ds = trainer.train_dataset
        undo.append((ds, "queue", ds.queue))
        ds.queue = QueueProxy(ds.queue, log, next_step)   # times each blocking get(); records {"k": "sample", ...}

    # optimizer span, step boundaries, logged metrics, torch.profiler window, py-spy start marker
    cb = StepCallback(trainer, log, cfg)                  # a transformers.TrainerCallback
    trainer.add_callback(cb)
    undo_callback(undo, trainer, cb)
    wrap_log(trainer, log, undo)                          # {"k": "log", "step", "metrics"} on rank 0
    return undo


# ------------------------------------------------------------------------------------------------------- loop hooks
_turn_reqs = contextvars.ContextVar("agprof_turn_reqs", default=None)
_group = contextvars.ContextVar("agprof_group", default=None)

def build_profiled_loop(base_cls, cfg, **loop_kwargs):
    """Runs in the spawned rollout child. Module-level so the child can import it by name."""
    cls = type("Profiled" + base_cls.__name__, (LoopHooks, base_cls), {"_agprof_cfg": cfg})
    return cls(**loop_kwargs)

class LoopHooks:
    """Mixin placed in front of the user's loop class. Every method calls super() and records around it."""

    def __init__(self, **kw):
        super().__init__(**kw)
        allow_ptrace()
        self._ag = SpanLog(self._agprof_cfg.out, "rollout")
        self._ag_ids = itertools.count()
        self._ag_status = {hook: resolves_all(self, names) for hook, names in LOOP_NAMES.items()}
        self._ag.rec("hooks", status=self._ag_status)
        if self._ag_status["gauges"]:
            threading.Thread(target=self._ag_gauges, daemon=True).start()   # 2 Hz: depth, running, caps, allowance
        threading.Thread(target=self._ag_close_on_stop, daemon=True).start()

    async def generate_one(self, prompt, tools, group_id=0):
        reqs = []; a = _turn_reqs.set(reqs); b = _group.set(group_id)
        try:
            rollout = await super().generate_one(prompt, tools, group_id=group_id)
        finally:
            _turn_reqs.reset(a); _group.reset(b)
        remember(rollout, reqs)                       # so _score_group can tie samples back to requests
        return rollout

    async def generate_one_turn(self, prompt_ids):
        rid, v, t0 = next(self._ag_ids), self.model_version, time.time()
        self._ag.rec("req0", id=rid, t0=t0, p=len(prompt_ids), v=v, g=_group.get())
        try:
            turn = await super().generate_one_turn(prompt_ids)
        except BaseException as e:
            self._ag.rec("req_err", id=rid, t1=time.time(), err=type(e).__name__); raise
        self._ag.rec("req", id=rid, t0=t0, t1=time.time(), p=len(prompt_ids), c=len(turn.output_ids), v=v, g=_group.get())
        if _turn_reqs.get() is not None: _turn_reqs.get().append(rid)
        return turn

    async def _score_group(self, group):
        t0 = time.time()
        samples = await super()._score_group(group)
        self._ag.span("score", t0, time.time(), group_id=group.group_id, kept=bool(samples))
        self._ag.rec("group", gid=group.group_id, reqs=requests_of(group), kept=bool(samples), v=group.model_version)
        return samples

    def _push_metrics(self, values):
        now = time.time()
        if "rollout/backpressure_s" in values: self._ag.span("backpressure", now - values["rollout/backpressure_s"], now)
        if "rollout/score_block_s" in values:  self._ag.span("score_block", now - values["rollout/score_block_s"], now)
        super()._push_metrics(values)
