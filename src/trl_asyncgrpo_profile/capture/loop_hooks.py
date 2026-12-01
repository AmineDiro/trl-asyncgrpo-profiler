"""
Hooks on the rollout loop. They run in the spawned rollout child, as a mixin placed in front of the user's loop class.

Records written to `<out>/rollout.jsonl`: `req0` / `req` per generation request, a `score` span and a `group` record per
scored group, `backpressure` and `score_block` spans, and gauges (`q`) every 0.5 s.
"""

import contextvars
import itertools
import time
import threading

from .compat import LOOP_NAMES, probe
from .ptrace import allow_ptrace
from .spanlog import SpanLog


_turn_reqs: contextvars.ContextVar = contextvars.ContextVar("agprof_turn_reqs", default=None)
_group_of: contextvars.ContextVar = contextvars.ContextVar("agprof_group", default=None)


def build_profiled_loop(base_cls, cfg, **loop_kwargs):
    """What the child calls in place of `loop_cls`. Module-level, so the spawned child can import it by name."""
    cls = type("Profiled" + base_cls.__name__, (LoopHooks, base_cls), {"_agprof_cfg": cfg})
    return cls(**loop_kwargs)


def _finite(x):
    x = float(x)
    return x if x == x and abs(x) != float("inf") else None


class LoopHooks:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        allow_ptrace()
        self._ag = SpanLog(self._agprof_cfg.out, "rollout")
        self._ag_ids = itertools.count()
        self._ag_by_completion = {}  # id(rollout.completion_ids) -> request ids of that rollout
        self._ag_status = probe(self, LOOP_NAMES)
        self._ag.rec("hooks", status=self._ag_status)
        if self._ag_status["gauges"] == "ok":
            threading.Thread(target=self._ag_gauges, daemon=True, name="agprof-gauges").start()
        if self._ag_status["stop"] == "ok":
            threading.Thread(target=self._ag_close_at_stop, daemon=True, name="agprof-close").start()

    def _ag_close_at_stop(self):
        while not self._stop_event.is_set():
            time.sleep(0.5)
        self._ag.close()
        open(f"{self._ag.out}/rollout.done", "w").close()

    def _ag_gauges(self):
        while True:
            try:
                self._ag.rec(
                    "q",
                    t=time.time(),
                    depth=self.rollout_buffer.qsize(),
                    in_flight=self._concurrency,
                    score_q=self._groups_to_score.qsize(),
                    kv_cap=self._kv_cap,
                    unqueued=self._rollouts_unqueued,
                    produced_tokens=self._produced_tokens,
                    allowance=self._token_allowance.value,
                    tokens_per_rollout=self._tokens_per_rollout,
                    version=self.model_version,
                )
            except Exception as e:  # never kill the child over a gauge
                self._ag.rec("q_err", t=time.time(), err=repr(e))
            time.sleep(0.5)

    async def generate_one(self, prompt, tools, group_id=0):
        reqs = []
        token_r = _turn_reqs.set(reqs)
        token_g = _group_of.set(group_id)
        try:
            rollout = await super().generate_one(prompt, tools, group_id=group_id)
        finally:
            _turn_reqs.reset(token_r)
            _group_of.reset(token_g)
        self._ag_by_completion[id(rollout.completion_ids)] = reqs
        return rollout

    async def generate_one_turn(self, prompt_ids):
        rid = next(self._ag_ids)
        version = self.model_version
        t0 = time.time()
        self._ag.rec("req0", id=rid, t0=t0, p=len(prompt_ids), v=version, g=_group_of.get())
        try:
            turn = await super().generate_one_turn(prompt_ids)
        except BaseException as e:
            self._ag.rec("req_err", id=rid, t1=time.time(), err=type(e).__name__)
            raise
        t1 = time.time()
        self._ag.rec(
            "req", id=rid, t0=t0, t1=t1, p=len(prompt_ids), c=len(turn.output_ids), v=version,
            v_end=self.model_version, g=_group_of.get(),
        )  # fmt: skip
        reqs = _turn_reqs.get()
        if reqs is not None:
            reqs.append(rid)
        return turn

    async def _score_group(self, group):
        t0 = time.time()
        samples = await super()._score_group(group)
        t1 = time.time()
        try:
            req_lists = [self._ag_by_completion.pop(id(ids), []) for ids in group.completions_ids]
            # One training sample per sequence, in rollout order (`_score_group` zips the group's lists in order)
            i = 0
            for reqs, sequences in zip(req_lists, group.completions_sequences, strict=True):
                for _ in sequences:
                    if samples:
                        samples[i].metrics["_agprof_req"] = reqs[-1] if reqs else -1
                    i += 1
            rewards = [_finite(r) for r in group.rewards] if group.rewards is not None else []
            self._ag.span(
                "score", t0, t1, group_id=group.group_id, n=len(group.completions), kept=bool(samples),
                model_version=group.model_version, queued_s=time.monotonic() - group.queued_at - (t1 - t0),
            )  # fmt: skip
            self._ag.rec("group", gid=group.group_id, reqs=req_lists, kept=bool(samples), rewards=rewards,
                         v=group.model_version, t=t1)  # fmt: skip
        except Exception as e:
            self._ag.errors += 1
            self._ag.rec("hook_err", hook="score", err=repr(e))
        return samples

    def _push_metrics(self, values):
        now = time.time()
        if "rollout/backpressure_s" in values:
            self._ag.span("backpressure", now - values["rollout/backpressure_s"], now)
        if "rollout/score_block_s" in values:
            self._ag.span("score_block", now - values["rollout/score_block_s"], now)
        super()._push_metrics(values)
