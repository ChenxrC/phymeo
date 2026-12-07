"""Read-only WDDM memory sampling for the Graph benchmark's actual Python PID.

The CIM mechanism follows rendering/examples/_r4_resources.py. This standalone
copy belongs to the installable physics package, and binds the CUDA device LUID
instead of a Vulkan LUID. Query intervals crossing a measured route boundary
are excluded. Observed maxima are sampled process usage, not exact allocation
high-water marks and not the device's total used memory.
"""

import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from time import time_ns

_NAME = re.compile(r"^pid_(\d+)_luid_0x([0-9a-f]+)_0x([0-9a-f]+)_phys_(\d+)$", re.I)


def parse_counter_name(name):
    match = _NAME.fullmatch(name)
    if match is None:
        raise ValueError("unrecognized WDDM GPU process counter name")
    pid, high, low, physical = match.groups()
    luid = int(low, 16).to_bytes(4, "little") + int(high, 16).to_bytes(4, "little")
    return int(pid), luid.hex(), int(physical)


def cuda_adapter(ordinal=0):
    """Bind the same CUDA ordinal as TyxWorldBatch, without using GPU total memory."""
    result = {"source": "CUDA Driver cuDeviceGetLuid", "ordinal": ordinal,
              "luid_hex": None, "node_mask": None, "name": None, "error": None}
    if sys.platform != "win32":
        result["error"] = "WDDM/CUDA LUID is Windows-only"
        return result
    try:
        driver = ctypes.WinDLL("nvcuda.dll")
        init = driver.cuInit
        init.argtypes, init.restype = [ctypes.c_uint], ctypes.c_int
        get_device = driver.cuDeviceGet
        get_device.argtypes, get_device.restype = [ctypes.POINTER(ctypes.c_int), ctypes.c_int], ctypes.c_int
        get_luid = driver.cuDeviceGetLuid
        get_luid.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint), ctypes.c_int]
        get_luid.restype = ctypes.c_int
        get_name = driver.cuDeviceGetName
        get_name.argtypes, get_name.restype = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int], ctypes.c_int
        device = ctypes.c_int()
        code = init(0)
        if code:
            raise RuntimeError(f"cuInit failed with CUDA status {code}")
        code = get_device(ctypes.byref(device), ordinal)
        if code:
            raise RuntimeError(f"cuDeviceGet failed with CUDA status {code}")
        luid, mask = ctypes.create_string_buffer(8), ctypes.c_uint()
        code = get_luid(luid, ctypes.byref(mask), device.value)
        if code:
            raise RuntimeError(f"cuDeviceGetLuid failed with CUDA status {code}")
        name = ctypes.create_string_buffer(256)
        code = get_name(name, len(name), device.value)
        if code:
            raise RuntimeError(f"cuDeviceGetName failed with CUDA status {code}")
        result.update(luid_hex=luid.raw.hex(), node_mask=mask.value,
                      name=name.value.decode("utf-8", errors="replace"))
    except (OSError, AttributeError, RuntimeError) as error:
        result["error"] = str(error)
    return result


def summarize(samples, *, pid, luid, start_ns, end_ns, period_s):
    if end_ns < start_ns:
        raise ValueError("memory sample window is reversed")
    selected, errors, crossing = [], [], 0
    for sample in samples:
        q0 = sample["query_started_wall_ns"]
        q1 = sample["query_finished_wall_ns"]
        if q1 < q0:
            errors.append("query wall clock moved backwards; sample excluded")
            continue
        if q1 < start_ns or q0 > end_ns:
            continue
        if q0 < start_ns or q1 > end_ns:
            crossing += 1
            continue
        if sample["status"] != "ok":
            errors.append(sample.get("error", "counter unavailable"))
            continue
        matched = []
        for row in sample["rows"]:
            try:
                row_pid, row_luid, physical = parse_counter_name(row["name"])
            except ValueError:
                continue
            if row_pid != pid or luid is None or row_luid != luid.lower():
                continue
            values = (row["dedicated_bytes"], row["shared_bytes"])
            if any(type(value) is not int or value < 0 for value in values):
                raise ValueError("WDDM memory values must be nonnegative byte counts")
            matched.append((physical, *values))
        if len({row[0] for row in matched}) != len(matched):
            raise ValueError("duplicate WDDM PID/LUID/physical-node counter")
        if matched:
            selected.append({"query_started_wall_ns": q0, "query_finished_wall_ns": q1,
                             "dedicated_bytes": sum(row[1] for row in matched),
                             "shared_bytes": sum(row[2] for row in matched),
                             "physical_nodes": [row[0] for row in matched]})
    times = sorted(row["query_finished_wall_ns"] for row in selected)
    all_gaps = np_free_gaps([start_ns, *times, end_ns])
    return {
        "source": "Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory",
        "pid": pid, "cuda_luid_hex": luid, "adapter_bound": luid is not None,
        "window_wall_time_ns": [start_ns, end_ns], "requested_period_s": period_s,
        "timestamp_resolution_s": .001,
        "sample_count": len(selected), "boundary_crossing_queries_excluded": crossing,
        "max_sample_gap_s": max(np_free_gaps(times), default=None),
        "max_unobserved_gap_including_endpoints_s": max(all_gaps),
        "peak_dedicated_bytes": max((row["dedicated_bytes"] for row in selected), default=None),
        "peak_shared_bytes": max((row["shared_bytes"] for row in selected), default=None),
        "samples": selected, "errors": sorted(set(errors)),
        "availability": "sampled" if selected else "unavailable",
        "unavailable_reason": None if selected else (
            "CUDA adapter LUID unavailable" if luid is None else "no complete query matched this PID/adapter/window"
        ),
        "scope": "actual benchmark Python PID on selected CUDA adapter, all matching physical nodes",
        "limitations": "sampled WDDM process dedicated/shared usage, not exact peak or isolated graph allocation; CIM cadence may miss short peaks",
    }


def np_free_gaps(times):
    return [(b - a) / 1e9 for a, b in zip(times, times[1:])]


class WindowsProcessMemory:
    def __init__(self, output, *, period_s=.25):
        if isinstance(period_s, bool) or not isinstance(period_s, (int, float)) or not .05 <= period_s <= 60:
            raise ValueError("memory sampling period must be 0.05..60 seconds")
        self.period_s = float(period_s)
        self.pid = os.getpid()
        self.output = Path(output)
        self.adapter = None
        self.samples = []
        self.error = None
        self.process = self.thread = self.stream = None
        self.started = threading.Event()

    def start(self):
        self.stream = self.output.open("x", encoding="utf-8")
        self.adapter = cuda_adapter(0)
        if sys.platform != "win32":
            self.error = "Windows GPUProcessMemory counter unavailable on this platform"
            return
        script = r'''
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false)
while ($true) {
  $taskStart=[DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
  try {
    $taskRows=@(Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory |
      Where-Object { $_.Name -match '^pid_PIDVALUE_' } |
      ForEach-Object { @{name=$_.Name; dedicated_bytes=[uint64]$_.DedicatedUsage; shared_bytes=[uint64]$_.SharedUsage} })
    @{status='ok'; query_started_ms=$taskStart; query_finished_ms=[DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds(); rows=$taskRows} | ConvertTo-Json -Depth 5 -Compress
  } catch {
    @{status='error'; query_started_ms=$taskStart; query_finished_ms=[DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds(); error=$_.Exception.Message; rows=@()} | ConvertTo-Json -Depth 5 -Compress
  }
  Start-Sleep -Milliseconds INTERVALVALUE
}
'''.replace("PIDVALUE", str(self.pid)).replace("INTERVALVALUE", str(round(self.period_s * 1000)))
        try:
            self.process = subprocess.Popen(
                ["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", script],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                encoding="utf-8", errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as error:
            self.error = f"cannot start hidden process sampler: {error}"
            return
        self.thread = threading.Thread(target=self._read, name="h06-pid-memory", daemon=True)
        self.thread.start()
        # Startup is outside every measured route, with a bounded wait.
        self.started.wait(timeout=10)
        if not self.started.is_set():
            self.error = "no sampler output within the 10 second startup window"

    def _read(self):
        for line in self.process.stdout:
            stamp = time_ns()
            try:
                value = json.loads(line)
                if not isinstance(value.get("rows"), list):
                    raise ValueError("WDDM rows are not an array")
                value["query_started_wall_ns"] = int(value.pop("query_started_ms")) * 1_000_000
                value["query_finished_wall_ns"] = int(value.pop("query_finished_ms")) * 1_000_000
                value["received_wall_time_ns"] = stamp
            except (ValueError, TypeError, KeyError) as error:
                value = {"status": "error", "error": f"{error}: {line.strip()}", "rows": [],
                         "query_started_wall_ns": stamp, "query_finished_wall_ns": stamp,
                         "received_wall_time_ns": stamp}
            self.samples.append(value)
            self.stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
            self.stream.flush()
            self.started.set()

    def stop(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                raise RuntimeError("WDDM reader did not stop after its child exited")
            self.process.stdout.close()
            self.process = None
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def report(self, start_ns, end_ns):
        result = summarize(tuple(self.samples), pid=self.pid, luid=self.adapter["luid_hex"],
                           start_ns=start_ns, end_ns=end_ns, period_s=self.period_s)
        result["adapter"] = self.adapter
        result["raw_samples_path"] = str(self.output)
        result["sampler_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        result["nvml_cross_check"] = {"status": "not_requested", "process_bytes": None}
        if self.error:
            result["errors"].append(self.error)
        return result
