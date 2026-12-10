"""
Telemetry sidecar, started by trainer rank 0. One JSON line per tick (2 Hz) in `<out>/telemetry.jsonl`:

- every GPU NVML can see: utilization, memory, power, SM clock, NVLink and PCIe byte counters, and the pids on it
- every process of the run: CPU %, RSS, threads. Trainer ranks and the rollout child are found from the pid files
  their span logs write; vLLM's processes from their process titles, under the `vllm serve` launcher of our port
- the host: CPU %, memory, NIC byte counters
- the vLLM server's `/metrics`, per engine

With `--gpu-log` it only samples the GPUs, for `agprof exec --out` (see `gpu_log`).

It also probes `/health` on a new connection every 0.5 s (`health_probe.jsonl`) and runs py-spy on four processes, plus
the rollout child's session worker processes (`rollout_w<k>`), from the moment `pyspy_go` appears until `pyspy_stop` does.

    python -m trl_asyncgrpo_profile.capture.sidecar --out <dir> --parent <pid> [--vllm-url URL]
"""

import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
import traceback
import urllib.parse
import urllib.request

import psutil


PERIOD = 0.5
UINT_MAX = 0xFFFFFFFF
PYSPY_MAX_S = 600

_stop = threading.Event()


def _on_term(*_):
    _stop.set()


# ----------------------------------------------------------------------------------------------------------------- NVML
class Gpus:
    def __init__(self, status):
        import pynvml as nv

        self.nv = nv
        nv.nvmlInit()
        self.handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]
        # NVML only sees the job's own GPUs, numbered from 0 in every job: a GPU is its UUID, on this host
        status["host"] = socket.gethostname()
        status["gpus"] = [
            {"nvml_index": i, "name": nv.nvmlDeviceGetName(h), "uuid": nv.nvmlDeviceGetUUID(h),
             "pci": nv.nvmlDeviceGetPciInfo(h).busId, "mem_total_gb": nv.nvmlDeviceGetMemoryInfo(h).total / 2**30}
            for i, h in enumerate(self.handles)
        ]  # fmt: skip
        status["driver"] = nv.nvmlSystemGetDriverVersion()
        status["cuda_driver"] = nv.nvmlSystemGetCudaDriverVersion_v2()
        # Probe which counter fields this driver/GPU supports; keep the first that works for each quantity.
        candidates = {
            "nvlink_tx": [(nv.NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX, UINT_MAX, 1024), (nv.NVML_FI_DEV_NVLINK_COUNT_XMIT_BYTES, UINT_MAX, 1)],
            "nvlink_rx": [(nv.NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX, UINT_MAX, 1024), (nv.NVML_FI_DEV_NVLINK_COUNT_RCV_BYTES, UINT_MAX, 1)],
            "pcie_tx": [(nv.NVML_FI_DEV_PCIE_COUNT_TX_BYTES, 0, 1)],
            "pcie_rx": [(nv.NVML_FI_DEV_PCIE_COUNT_RX_BYTES, 0, 1)],
        }  # fmt: skip
        self.fields = {}
        status["fields"] = {}
        for key, cands in candidates.items():
            for fid, scope, to_bytes in cands:
                try:
                    vals = self.read_fields(self.handles[0], [(fid, scope)]) if self.handles else [None]
                except Exception as e:  # noqa: BLE001
                    status.setdefault("field_errors", {})[f"{key}:{fid}"] = repr(e)
                    continue
                if vals[0] is not None:
                    self.fields[key] = (fid, scope)
                    status["fields"][key] = {"field_id": fid, "scope": scope, "to_bytes": to_bytes}
                    break
        self.keys = list(self.fields)
        self.specs = [self.fields[k] for k in self.keys]

    def read_fields(self, h, specs):
        out = []
        for a in self.nv.nvmlDeviceGetFieldValues(h, list(specs)):
            if a.nvmlReturn != 0:
                out.append(None)
                continue
            out.append({0: a.value.dVal, 1: a.value.uiVal, 2: a.value.ulVal, 3: a.value.ullVal, 4: a.value.sllVal,
                        5: a.value.siVal, 6: a.value.usVal}.get(a.valueType, a.value.ullVal))  # fmt: skip
        return out

    def sample(self):
        nv = self.nv
        g = {}
        for i, h in enumerate(self.handles):
            try:
                u = nv.nvmlDeviceGetUtilizationRates(h)
                m = nv.nvmlDeviceGetMemoryInfo(h)
                d = {"util": u.gpu, "mem_gb": round(m.used / 2**30, 3),
                     "power_w": nv.nvmlDeviceGetPowerUsage(h) / 1000.0,
                     "sm_clock_mhz": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)}  # fmt: skip
                if self.specs:
                    for k, v in zip(self.keys, self.read_fields(h, self.specs)):
                        d[k] = v
                try:
                    d["pids"] = [p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(h)]
                except nv.NVMLError:
                    pass
                g[str(i)] = d
            except nv.NVMLError as e:
                g[str(i)] = {"error": str(e)}
        return g


# ------------------------------------------------------------------------------------------------------------ processes
class Procs:
    def __init__(self, out, parent, port):
        self.out, self.parent, self.port = out, parent, port
        self.procs: dict[int, psutil.Process] = {}
        self.roles: dict[int, str] = {}
        self.uid = os.getuid()
        self.launcher_seen = False

    def _vllm_role(self, cmd):
        m = re.match(r"VLLM::APIServer_(\d+)", cmd)
        if m:
            return f"vllm_api_{m.group(1)}"
        m = re.match(r"VLLM::EngineCore_DP(\d+)", cmd)
        if m:
            return f"vllm_engine_{m.group(1)}"
        if cmd.startswith("VLLM::EngineCore"):
            return "vllm_engine_0"
        if cmd.startswith("VLLM::DPCoordinator"):
            return "vllm_coordinator"
        return None

    @staticmethod
    def _is_launcher(cmd):
        return bool(re.search(r"(^|[\s/])vllm serve\b", cmd)) or bool(re.search(r"bin/vllm\s+serve\b", cmd))

    def scan(self):
        pidfiles = {}
        for name in os.listdir(self.out):
            if name.endswith(".pid"):
                try:
                    pidfiles[int(open(os.path.join(self.out, name)).read().strip())] = name[:-4]
                except (OSError, ValueError):
                    pass
        mine = {}  # this user's processes: the owner of /proc/<pid> first, so only those are read
        for pid in os.listdir("/proc"):
            try:
                if pid.isdigit() and os.stat(f"/proc/{pid}").st_uid == self.uid:
                    p = psutil.Process(int(pid))
                    mine[p.pid] = (p, p.ppid(), " ".join(p.cmdline()))
            except (OSError, psutil.Error):
                pass
        launchers = {pid for pid, (_, _, cmd) in mine.items() if self._is_launcher(cmd)}
        if self.port is not None:
            ours = {pid for pid in launchers if re.search(rf"--port[ =]{self.port}\b", mine[pid][2])}
            # no --port on any launcher's command line: the server runs on its default port, take what there is
            launchers = ours or {pid for pid in launchers if "--port" not in mine[pid][2]}

        def under_launcher(pid):
            seen = 0
            while pid in mine and seen < 12:
                if pid in launchers:
                    return True
                pid = mine[pid][1]
                seen += 1
            return False

        found = {}
        for pid, (p, ppid, cmd) in mine.items():
            role = pidfiles.get(pid)
            if role is None and pid == os.getpid():
                role = "sampler"
            if role is None and pid in launchers:
                role = "vllm_launcher"
            if role is None and "accelerate" in cmd and "launch" in cmd and pid == self.parent_ppid():
                role = "accelerate_launcher"
            if role is None:
                r = self._vllm_role(cmd)
                if r and (under_launcher(pid) or not launchers):
                    role = r
            if role is None and (cmd.startswith("py-spy") or "/py-spy" in cmd) and ppid == os.getpid():
                role = "py-spy"
            if role is None and launchers and under_launcher(pid):
                # an unnamed process of the server, e.g. the GPU worker each engine spawns under data parallelism: the
                # builder names it from its parent and from the GPU NVML lists it on
                role = f"other:{pid}"
            if role is not None:
                found[pid] = (p, ppid, cmd, role)
        for pid, (p, ppid, cmd, role) in found.items():
            if self.roles.get(pid) == role:
                continue
            self.roles[pid] = role
            self.procs[pid] = p
            try:
                p.cpu_percent(None)
            except psutil.Error:
                pass
            with open(os.path.join(self.out, "processes.jsonl"), "a") as f:
                f.write(json.dumps({"t": time.time(), "pid": pid, "ppid": ppid, "role": role, "cmd": cmd[:300]}) + "\n")
            if role == "vllm_launcher" and not self.launcher_seen:
                self.launcher_seen = True
                self._write_vllm_args(p, cmd)

    def parent_ppid(self):
        try:
            return psutil.Process(self.parent).ppid()
        except psutil.Error:
            return None

    def _write_vllm_args(self, p, cmd):
        try:
            chunk = p.environ().get("VLLM_V1_OUTPUT_PROC_CHUNK_SIZE", "unset")
        except psutil.Error:
            chunk = "unknown"
        i = cmd.find("vllm serve")
        with open(os.path.join(self.out, "vllm_args.txt"), "w") as f:
            f.write(f"VLLM_V1_OUTPUT_PROC_CHUNK_SIZE={chunk} {cmd[i:] if i >= 0 else cmd}\n")

    def sample(self):
        pr = {}
        for pid, p in list(self.procs.items()):
            try:
                with p.oneshot():
                    pr[self.roles[pid]] = {"pid": pid, "cpu": p.cpu_percent(None),
                                           "rss_gb": round(p.memory_info().rss / 2**30, 3), "thr": p.num_threads()}  # fmt: skip
            except psutil.Error:
                self.procs.pop(pid, None)
        return pr


def sample_host():
    vm = psutil.virtual_memory()
    nics = psutil.net_io_counters(pernic=True)
    lo = nics.get("lo")
    rest = [v for k, v in nics.items() if k != "lo"]
    return {
        "cpu": psutil.cpu_percent(None),
        "mem_used_gb": round((vm.total - vm.available) / 2**30, 3),
        "lo_tx": lo.bytes_sent if lo else None,
        "lo_rx": lo.bytes_recv if lo else None,
        "eth_tx": sum(v.bytes_sent for v in rest),
        "eth_rx": sum(v.bytes_recv for v in rest),
    }


# ----------------------------------------------------------------------------------------------------------------- vLLM
def scrape_vllm(url):
    t0 = time.time()
    try:
        with urllib.request.urlopen(f"{url}/metrics", timeout=1.5) as r:
            text = r.read().decode()
    except Exception as e:  # noqa: BLE001
        return {"error": type(e).__name__, "scrape_s": time.time() - t0}
    out = {"scrape_s": time.time() - t0}
    want = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc", "generation_tokens_total",
            "prompt_tokens_total", "num_preemptions_total")  # fmt: skip
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        m = re.match(r"vllm:(\w+)\{([^}]*)\} (\S+)$", line)
        if not m or m.group(1) not in want:
            continue
        eng = re.search(r'engine="(\d+)"', m.group(2))
        eng = eng.group(1) if eng else "0"
        d = out.setdefault(eng, {})
        d[m.group(1)] = d.get(m.group(1), 0.0) + float(m.group(3))
    return out


class Scraper(threading.Thread):
    """Keeps the latest /metrics result, so a slow or saturated API server never delays the NVML/psutil tick."""

    def __init__(self, url):
        super().__init__(daemon=True, name="vllm-scrape")
        self.url = url
        self.latest = {"error": "no scrape yet", "t": None}

    def run(self):
        while not _stop.is_set():
            t0 = time.time()
            try:
                res = scrape_vllm(self.url)
            except Exception as e:  # noqa: BLE001
                res = {"error": repr(e), "scrape_s": time.time() - t0}
            res["t"] = time.time()
            self.latest = res
            time.sleep(max(0.0, PERIOD - (time.time() - t0)))


def health_probe(url, path):
    """GET /health every 0.5 s (30 s timeout), each in its own thread so a stalled request never delays the next."""
    lock = threading.Lock()
    f = open(path, "a", buffering=1)

    def probe(t0):
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=30) as r:
                status = r.status
            lat = time.time() - t0
        except Exception as e:  # noqa: BLE001
            status, lat = type(e).__name__, None
        with lock:
            f.write(json.dumps({"t": t0, "lat": lat, "status": status, "t_done": time.time()}) + "\n")

    nxt = time.time()
    while not _stop.is_set():
        threading.Thread(target=probe, args=(time.time(),), daemon=True).start()
        nxt += 0.5
        time.sleep(max(0.0, nxt - time.time()))


# --------------------------------------------------------------------------------------------------------------- py-spy
NATIVE_RATE = int(os.environ.get("AGPROF_PYSPY_NATIVE_RATE", "20"))


class PySpy:
    LANES = ("trainer_r0", "rollout", "vllm_api_0", "vllm_engine_0")

    def __init__(self, out, binary, procs):
        self.out, self.bin, self.procs = out, binary, procs
        self.t0 = None
        self.running = []
        self.rates = {}
        self.finished = False

    def _info(self, duration, targets=None):
        if targets is not None:
            self.targets = targets
        with open(os.path.join(self.out, "pyspy.json"), "w") as f:
            json.dump({"t0": self.t0, "duration_s": duration, "rate_hz": 100, "targets": self.targets, "rates": self.rates}, f)

    def tick(self, stopping=False):
        if self.finished:
            return
        if self.t0 is None:
            if stopping or not os.path.exists(os.path.join(self.out, "pyspy_go")):
                return
            self.t0 = time.time()
            by_role = {r: pid for pid, r in self.procs.roles.items()}
            targets = {lane: by_role.get(lane) for lane in self.LANES}
            targets.update(sorted((r, pid) for r, pid in by_role.items() if r.startswith("rollout_w")))  # capture/workers.py
            targets.update(sorted((r, pid) for r, pid in by_role.items() if r.startswith("trainer_r")))  # every rank
            # one API server (vLLM's default without data parallelism) runs in the `vllm serve` process itself: there is
            # no VLLM::APIServer_0 child, so the launcher is the API server
            if targets["vllm_api_0"] is None and not any(r.startswith("vllm_api_") for r in by_role):
                targets["vllm_api_0"] = by_role.get("vllm_launcher")
            if self.bin is None:
                for lane in targets:
                    open(os.path.join(self.out, f"pyspy_{lane}.log"), "w").write("py-spy not found on PATH\n")
                self._info(0, targets)
                self.finished = True
                return
            for lane, pid in targets.items():
                if pid is None:
                    continue
                cmd = [self.bin, "record", "--pid", str(pid), "--duration", str(PYSPY_MAX_S), "--rate", "100",
                       "--format", "raw", "--nonblocking", "--threads", "-o", os.path.join(self.out, f"flame_{lane}.txt")]  # fmt: skip
                log = open(os.path.join(self.out, f"pyspy_{lane}.log"), "w")
                self.running.append((lane, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)))
            # AGPROF_PYSPY_NATIVE=1: a second sampler on the rollout child with native frames (C code under tool
            # calls, e.g. sqlite). Native unwinding stops the process for each sample, so it runs at a lower rate.
            if os.environ.get("AGPROF_PYSPY_NATIVE") == "1" and targets.get("rollout") is not None:
                lane = "rollout_native"
                cmd = [self.bin, "record", "--pid", str(targets["rollout"]), "--duration", str(PYSPY_MAX_S), "--rate", str(NATIVE_RATE),
                       "--format", "raw", "--native", "--threads", "-o", os.path.join(self.out, f"flame_{lane}.txt")]  # fmt: skip
                log = open(os.path.join(self.out, f"pyspy_{lane}.log"), "w")
                self.running.append((lane, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)))
                self.rates[lane] = NATIVE_RATE
            self._info(PYSPY_MAX_S, targets)
            return
        asked = stopping or os.path.exists(os.path.join(self.out, "pyspy_stop")) or time.time() - self.t0 > PYSPY_MAX_S
        if asked:
            duration = time.time() - self.t0
            for _, p in self.running:
                if p.poll() is None:
                    p.send_signal(signal.SIGINT)  # py-spy writes its output on Ctrl-C
            end = time.time() + 30
            while time.time() < end and any(p.poll() is None for _, p in self.running):
                time.sleep(0.2)
            for _, p in self.running:
                if p.poll() is None:
                    p.kill()
            self._info(duration)
            with open(os.path.join(self.out, "pyspy_exit.json"), "w") as f:
                json.dump({"t": time.time(), "codes": {lane: p.returncode for lane, p in self.running}}, f)
            self.finished = True


# ------------------------------------------------------------------------------------------------------------- GPU log
def gpu_log(out, parent, argv):
    """`agprof exec --out OUT`: the GPUs of the wrapped command's job, in `OUT/ext/gpu-<host>-<pid>.jsonl`. A job's NVML
    sees only its own GPUs, so a vLLM started in another job (or on another host) than the trainer is sampled here.
    First line: the GPUs and the command; then one line per tick until the command exits. No GPU: no file."""
    status = {}
    try:
        gpus = Gpus(status)
    except Exception:  # noqa: BLE001
        return
    if not gpus.handles:
        return
    with open(os.path.join(out, "ext", f"gpu-{status['host']}-{parent}.jsonl"), "a", buffering=1) as f:
        f.write(json.dumps({"k": "gpus", "t": time.time(), "host": status["host"], "argv": argv, "gpus": status["gpus"],
                            "fields": status["fields"]}) + "\n")  # fmt: skip
        next_t = time.time()
        while not _stop.is_set() and psutil.pid_exists(parent):
            f.write(json.dumps({"k": "gpu", "t": time.time(), "gpu": gpus.sample()}) + "\n")
            next_t += PERIOD
            time.sleep(max(0.0, next_t - time.time()))


# ----------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--parent", type=int, required=True)
    ap.add_argument("--vllm-url", default=None)
    ap.add_argument("--pyspy-bin", default=None)
    ap.add_argument("--gpu-log", nargs=argparse.REMAINDER, default=None, metavar="ARGV", help="only log the GPUs (agprof exec)")
    a = ap.parse_args()
    out = a.out
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    if a.gpu_log is not None:
        return gpu_log(out, a.parent, a.gpu_log)

    status = {"t_start": time.time()}
    try:
        status["ptrace_scope"] = open("/proc/sys/kernel/yama/ptrace_scope").read().strip()
    except OSError as e:
        status["ptrace_scope"] = repr(e)
    errlog = open(os.path.join(out, "sidecar_errors.log"), "a", buffering=1)
    gpus = None
    try:
        gpus = Gpus(status)
    except Exception:  # noqa: BLE001
        status["nvml_error"] = traceback.format_exc()[-400:]
    pyspy_bin = a.pyspy_bin or shutil.which("py-spy")
    status["pyspy_bin"] = pyspy_bin
    with open(os.path.join(out, "sampler_status.json"), "w") as f:
        json.dump(status, f, indent=1)

    port = urllib.parse.urlparse(a.vllm_url).port if a.vllm_url else None
    procs = Procs(out, a.parent, port)
    spy = PySpy(out, pyspy_bin, procs)
    scraper = None
    if a.vllm_url:
        scraper = Scraper(a.vllm_url)
        scraper.start()
        threading.Thread(target=health_probe, args=(a.vllm_url, os.path.join(out, "health_probe.jsonl")), daemon=True).start()

    tel = open(os.path.join(out, "telemetry.jsonl"), "a", buffering=1 << 16)
    psutil.cpu_percent(None)
    next_t = time.time()
    last_scan = 0.0
    last_flush = time.time()
    stop_file = os.path.join(out, "stop")
    while not _stop.is_set() and psutil.pid_exists(a.parent) and not os.path.exists(stop_file):
        now = time.time()
        rec = {"t": now}
        # Each part is guarded on its own: one failing source leaves a gap in that source only, never kills the loop
        parts = [("proc", procs.sample), ("host", sample_host), ("pyspy", spy.tick)]
        if gpus is not None:
            parts.insert(0, ("gpu", gpus.sample))
        if now - last_scan > 2.0:
            parts.insert(0, ("scan", procs.scan))
            last_scan = now
        for key, fn in parts:
            try:
                val = fn()
                if key not in ("scan", "pyspy"):
                    rec[key] = val
            except Exception:  # noqa: BLE001
                errlog.write(f"{now:.3f} {key}\n{traceback.format_exc()}\n")
                rec.setdefault("errors", []).append(key)
        rec.setdefault("gpu", {})
        rec.setdefault("proc", {})
        if scraper is not None:
            rec["vllm"] = dict(scraper.latest)
        else:
            rec["vllm"] = {"error": "no vllm url", "t": None}
        try:
            rec["cost_s"] = time.time() - now
            tel.write(json.dumps(rec) + "\n")
            if time.time() - last_flush > 5:
                tel.flush()
                last_flush = time.time()
        except Exception:  # noqa: BLE001
            errlog.write(f"{now:.3f} write\n{traceback.format_exc()}\n")
        next_t += PERIOD
        delay = next_t - time.time()
        if delay > 0:
            time.sleep(delay)
        else:
            next_t = time.time()
    _stop.set()
    tel.flush()
    try:
        spy.tick(stopping=True)
    except Exception:  # noqa: BLE001
        errlog.write(f"{time.time():.3f} pyspy stop\n{traceback.format_exc()}\n")


if __name__ == "__main__":
    main()
