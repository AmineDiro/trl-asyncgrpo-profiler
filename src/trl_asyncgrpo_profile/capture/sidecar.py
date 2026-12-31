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
import ctypes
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
import types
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
class _CtypesNVMLError(Exception):
    pass


class _NvmlPciInfo(ctypes.Structure):
    _fields_ = [
        ("busIdLegacy", ctypes.c_char * 16),
        ("domain", ctypes.c_uint),
        ("bus", ctypes.c_uint),
        ("device", ctypes.c_uint),
        ("pciDeviceId", ctypes.c_uint),
        ("pciSubSystemId", ctypes.c_uint),
        ("busId", ctypes.c_char * 32),
    ]


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _NvmlMemory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _NvmlProcessInfoV2(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


class _NvmlProcessInfoV1(ctypes.Structure):
    _fields_ = [("pid", ctypes.c_uint), ("usedGpuMemory", ctypes.c_ulonglong)]


class _NvmlValue(ctypes.Union):
    _fields_ = [
        ("dVal", ctypes.c_double),
        ("siVal", ctypes.c_int),
        ("uiVal", ctypes.c_uint),
        ("ulVal", ctypes.c_ulong),
        ("ullVal", ctypes.c_ulonglong),
        ("sllVal", ctypes.c_longlong),
        ("usVal", ctypes.c_ushort),
    ]


class _NvmlFieldValue(ctypes.Structure):
    _fields_ = [
        ("fieldId", ctypes.c_uint),
        ("scopeId", ctypes.c_uint),
        ("timestamp", ctypes.c_longlong),
        ("latencyUsec", ctypes.c_longlong),
        ("valueType", ctypes.c_int),
        ("nvmlReturn", ctypes.c_int),
        ("value", _NvmlValue),
    ]


class _CtypesNVML:
    """Stdlib ctypes fallback for pynvml using libnvidia-ml.so.1 so GPU telemetry works even when pynvml is absent."""

    NVMLError = _CtypesNVMLError
    NVML_CLOCK_SM = 1
    NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX = 138
    NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX = 139
    NVML_FI_DEV_PCIE_COUNT_TX_BYTES = 197
    NVML_FI_DEV_PCIE_COUNT_RX_BYTES = 198
    NVML_FI_DEV_NVLINK_COUNT_XMIT_BYTES = 202
    NVML_FI_DEV_NVLINK_COUNT_RCV_BYTES = 204
    _NVML_ERROR_INSUFFICIENT_SIZE = 7

    def __init__(self):
        self._lib = ctypes.CDLL("libnvidia-ml.so.1")
        self._errstr = getattr(self._lib, "nvmlErrorString", None)
        if self._errstr is not None:
            self._errstr.argtypes = [ctypes.c_int]
            self._errstr.restype = ctypes.c_char_p

    def _fn(self, *names):
        for n in names:
            fn = getattr(self._lib, n, None)
            if fn is not None:
                return fn
        raise _CtypesNVMLError(f"missing NVML symbol: {names}")

    def _check(self, rc):
        if rc != 0:
            msg = self._errstr(rc).decode("utf-8", "replace") if self._errstr is not None else f"rc={rc}"
            raise _CtypesNVMLError(msg)

    def nvmlInit(self):
        self._check(self._fn("nvmlInit_v2", "nvmlInit")())

    def nvmlDeviceGetCount(self):
        n = ctypes.c_uint()
        self._check(self._fn("nvmlDeviceGetCount_v2", "nvmlDeviceGetCount")(ctypes.byref(n)))
        return n.value

    def nvmlDeviceGetHandleByIndex(self, idx):
        h = ctypes.c_void_p()
        self._check(self._fn("nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex")(ctypes.c_uint(idx), ctypes.byref(h)))
        return h

    def nvmlDeviceGetName(self, h):
        buf = ctypes.create_string_buffer(96)
        self._check(self._fn("nvmlDeviceGetName")(h, buf, ctypes.c_uint(len(buf))))
        return buf.value.decode("utf-8", "replace")

    def nvmlDeviceGetUUID(self, h):
        buf = ctypes.create_string_buffer(96)
        self._check(self._fn("nvmlDeviceGetUUID")(h, buf, ctypes.c_uint(len(buf))))
        return buf.value.decode("utf-8", "replace")

    def nvmlDeviceGetPciInfo(self, h):
        info = _NvmlPciInfo()
        self._check(self._fn("nvmlDeviceGetPciInfo_v3", "nvmlDeviceGetPciInfo_v2", "nvmlDeviceGetPciInfo")(h, ctypes.byref(info)))
        return types.SimpleNamespace(busId=info.busId.decode("utf-8", "replace"))

    def nvmlDeviceGetMemoryInfo(self, h):
        m = _NvmlMemory()
        self._check(self._fn("nvmlDeviceGetMemoryInfo")(h, ctypes.byref(m)))
        return m

    def nvmlDeviceGetUtilizationRates(self, h):
        u = _NvmlUtilization()
        self._check(self._fn("nvmlDeviceGetUtilizationRates")(h, ctypes.byref(u)))
        return u

    def nvmlDeviceGetPowerUsage(self, h):
        mw = ctypes.c_uint()
        self._check(self._fn("nvmlDeviceGetPowerUsage")(h, ctypes.byref(mw)))
        return mw.value

    def nvmlDeviceGetClockInfo(self, h, clock):
        mhz = ctypes.c_uint()
        self._check(self._fn("nvmlDeviceGetClockInfo")(h, ctypes.c_int(clock), ctypes.byref(mhz)))
        return mhz.value

    def nvmlSystemGetDriverVersion(self):
        buf = ctypes.create_string_buffer(96)
        self._check(self._fn("nvmlSystemGetDriverVersion")(buf, ctypes.c_uint(len(buf))))
        return buf.value.decode("utf-8", "replace")

    def nvmlSystemGetCudaDriverVersion_v2(self):
        v = ctypes.c_int()
        self._check(self._fn("nvmlSystemGetCudaDriverVersion_v2", "nvmlSystemGetCudaDriverVersion")(ctypes.byref(v)))
        return v.value

    def nvmlDeviceGetComputeRunningProcesses(self, h):
        for name, st in (
            ("nvmlDeviceGetComputeRunningProcesses_v3", _NvmlProcessInfoV2),
            ("nvmlDeviceGetComputeRunningProcesses_v2", _NvmlProcessInfoV2),
            ("nvmlDeviceGetComputeRunningProcesses", _NvmlProcessInfoV1),
        ):
            fn = getattr(self._lib, name, None)
            if fn is None:
                continue
            count = ctypes.c_uint(64)
            arr = (st * count.value)()
            rc = fn(h, ctypes.byref(count), arr)
            if rc == self._NVML_ERROR_INSUFFICIENT_SIZE:
                arr = (st * count.value)()
                rc = fn(h, ctypes.byref(count), arr)
            self._check(rc)
            return [types.SimpleNamespace(pid=int(arr[i].pid), usedGpuMemory=int(arr[i].usedGpuMemory)) for i in range(count.value)]
        return []

    def nvmlDeviceGetFieldValues(self, h, specs):
        n = len(specs)
        arr = (_NvmlFieldValue * n)()
        for i, (fid, scope) in enumerate(specs):
            arr[i].fieldId = fid
            arr[i].scopeId = scope
        self._check(self._fn("nvmlDeviceGetFieldValues")(h, ctypes.c_int(n), arr))
        return [arr[i] for i in range(n)]


class Gpus:
    def __init__(self, status):
        try:
            import pynvml as nv

            status["nvml_backend"] = "pynvml"
        except ImportError:
            nv = _CtypesNVML()
            status["nvml_backend"] = "ctypes"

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
        m = re.match(r"VLLM::Worker_DP(\d+)", cmd)
        if m:
            return f"vllm_worker_{m.group(1)}"
        m = re.match(r"VLLM::Worker_TP(\d+)", cmd)
        if m:
            return f"vllm_worker_tp{m.group(1)}"
        if cmd.startswith("VLLM::DPCoordinator"):
            return "vllm_coordinator"
        return None

    @staticmethod
    def _is_launcher(cmd):
        return bool(re.search(r"(^|[\s/])vllm serve\b", cmd)) or bool(re.search(r"bin/vllm\s+serve\b", cmd))

    @staticmethod
    def _is_profiler_helper(cmd):
        return (
            cmd.startswith("py-spy")
            or "/py-spy" in cmd
            or "trl_asyncgrpo_profile/capture/stalls.py" in cmd
            or "trl_asyncgrpo_profile.capture.sidecar" in cmd
        )

    def scan(self):
        pidfiles = {}
        for name in os.listdir(self.out):
            if name.endswith(".pid"):
                try:
                    pidfiles[int(open(os.path.join(self.out, name)).read().strip())] = name[:-4]
                except (OSError, ValueError):
                    pass
        ext_dir = os.path.join(self.out, "ext")
        if os.path.isdir(ext_dir):
            env_idx = 0
            for name in sorted(os.listdir(ext_dir)):
                if name.endswith(".pid"):
                    try:
                        ep = int(open(os.path.join(ext_dir, name)).read().strip())
                        pidfiles.setdefault(ep, f"envsrv_{env_idx}" if name.startswith("envsrv-") else name[:-4])
                        if name.startswith("envsrv-"):
                            env_idx += 1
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

        def under(pid, roots):
            seen = 0
            cur = mine[pid][1] if pid in mine else None
            while cur in mine and seen < 12:
                if cur in roots:
                    return cur
                cur = mine[cur][1]
                seen += 1
            return None

        rollout_roots = {pid for pid, role in pidfiles.items() if role == "rollout"}
        envsrv_roots = {pid for pid, role in pidfiles.items() if role.startswith("envsrv_")}

        found = {}
        self.ppids = getattr(self, "ppids", {})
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
                if r and (under(pid, launchers) is not None or not launchers):
                    role = r
            if role is None and (cmd.startswith("py-spy") or "/py-spy" in cmd) and ppid == os.getpid():
                role = "py-spy"
            if role is None and not self._is_profiler_helper(cmd):
                if launchers and under(pid, launchers) is not None:
                    # an unnamed process of the server, e.g. the GPU worker each engine spawns under data parallelism:
                    # the builder names it from its parent and from the GPU NVML lists it on
                    role = f"other:{pid}"
                elif rollout_roots and under(pid, rollout_roots) is not None:
                    role = f"rollout_child_{pid}"
                elif envsrv_roots and under(pid, envsrv_roots) is not None:
                    role = f"envsrv_child_{pid}"
            if role is not None:
                found[pid] = (p, ppid, cmd, role)
        for pid, (p, ppid, cmd, role) in found.items():
            self.ppids[pid] = ppid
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
            for prefix in ("rollout_w", "rollout_child_", "trainer_r", "vllm_api_", "vllm_engine_", "vllm_worker_"):
                targets.update(sorted((r, pid) for r, pid in by_role.items() if r.startswith(prefix)))
            if "vllm_coordinator" in by_role:
                targets["vllm_coordinator"] = by_role["vllm_coordinator"]
            # Under DP=2, each VLLM::EngineCore_DPk spawns an unnamed GPU worker (`other:<pid>`): sample it as vllm_worker_k
            ppids = getattr(self.procs, "ppids", {})
            for pid, role in list(self.procs.roles.items()):
                if role.startswith("other:"):
                    prole = self.procs.roles.get(ppids.get(pid))
                    if prole and prole.startswith("vllm_engine_"):
                        wlane = "vllm_worker_" + prole.split("_")[-1]
                        targets.setdefault(wlane, pid)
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
