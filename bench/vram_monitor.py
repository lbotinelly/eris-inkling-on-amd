"""Background Windows GPU dedicated/shared VRAM and host RSS monitor."""

from __future__ import annotations

import csv
import ctypes
import io
import subprocess
import sys
import threading
import time
from typing import Any

_WIN_PROCS_INITIALIZED = False
_kernel32: Any = None
_psapi: Any = None
_PROCESS_MEMORY_COUNTERS_CLS: Any = None
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_PROCESS_VM_READ = 0x0010


def _ensure_win_psapi() -> bool:
    """Lazy-load Windows kernel32/psapi DLLs so pure CPU helpers import cleanly on Linux."""
    global _WIN_PROCS_INITIALIZED, _kernel32, _psapi, _PROCESS_MEMORY_COUNTERS_CLS
    if sys.platform != "win32":
        return False
    if _WIN_PROCS_INITIALIZED:
        return _kernel32 is not None and _psapi is not None
    _WIN_PROCS_INITIALIZED = True
    try:
        import ctypes.wintypes as wintypes

        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        _PROCESS_MEMORY_COUNTERS_CLS = _PROCESS_MEMORY_COUNTERS
        _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        _psapi = ctypes.WinDLL("psapi", use_last_error=True)
        return True
    except OSError:
        _kernel32 = None
        _psapi = None
        return False


def get_process_rss_mib(pid: int) -> float | None:
    """Return WorkingSetSize (RSS) in MiB for a Windows PID, or None if inaccessible/non-Windows."""
    if not _ensure_win_psapi():
        return None
    handle = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION | _PROCESS_VM_READ, False, pid)
    if not handle:
        return None
    try:
        pmc = _PROCESS_MEMORY_COUNTERS_CLS()
        pmc.cb = ctypes.sizeof(pmc)
        if _psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return pmc.WorkingSetSize / (1024.0 * 1024.0)
        return None
    finally:
        _kernel32.CloseHandle(handle)


def _parse_typeperf_snapshot() -> dict[str, dict[str, float]]:
    """Run one-shot typeperf sample and return per-LUID dedicated/shared MiB."""
    if sys.platform != "win32":
        return {}
    try:
        proc = subprocess.run(
            [
                "typeperf",
                "-sc",
                "1",
                r"\GPU Adapter Memory(*)\Dedicated Usage",
                r"\GPU Adapter Memory(*)\Shared Usage",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    rows = [ln for ln in proc.stdout.splitlines() if ln.startswith('"')]
    if len(rows) < 2:
        return {}
    header = next(csv.reader(io.StringIO(rows[0])))
    values = next(csv.reader(io.StringIO(rows[1])))
    by_luid: dict[str, dict[str, float]] = {}
    for col, val in zip(header[1:], values[1:]):
        try:
            mib = float(val) / (1024.0 * 1024.0)
        except ValueError:
            continue
        low = col.lower()
        start = low.find("(")
        end = low.find(")")
        luid = low[start + 1 : end] if start != -1 and end != -1 else "unknown"
        entry = by_luid.setdefault(luid, {})
        if "dedicated usage" in low:
            entry["dedicated_mib"] = mib
        elif "shared usage" in low:
            entry["shared_mib"] = mib
    return by_luid


def _select_adapter_luid(snap: dict[str, dict[str, float]], requested_luid: str | None) -> str | None:
    """Select an explicitly requested adapter LUID or fall back to the adapter with highest dedicated VRAM usage."""
    if not snap:
        return None
    if requested_luid:
        req = requested_luid.lower()
        for k in snap:
            if req == k.lower() or req in k.lower():
                return k
        return None
    return max(snap.keys(), key=lambda k: snap[k].get("dedicated_mib", 0.0))


def run_monitored_subprocess(
    cmd: list[str],
    *,
    env: dict[str, str] | None,
    monitor: "ResourceMonitor | None" = None,
    timeout: float = 1800.0,
) -> subprocess.CompletedProcess[str]:
    """Run a child process under ResourceMonitor tracking, terminating and reaping cleanly on timeout."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    if monitor is not None:
        monitor.add_pid(proc.pid)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate(timeout=5)
        raise
    except Exception:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        raise
    finally:
        if monitor is not None:
            monitor.remove_pid(proc.pid)


class ResourceMonitor:
    """Context-managed background sampler for GPU dedicated/shared VRAM and process RSS."""

    def __init__(
        self,
        total_vram_mib: float = 24560.0,
        interval_sec: float = 1.0,
        adapter_luid: str | None = None,
    ) -> None:
        self.total_vram_mib = total_vram_mib
        self.interval_sec = interval_sec
        self._requested_luid = adapter_luid
        self._pids: set[int] = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[str] | None = None

        self.target_luid: str | None = None
        self.baseline_dedicated_vram_mib: float | None = None
        self.baseline_shared_gpu_mem_mib: float | None = None
        self.peak_dedicated_vram_mib: float | None = None
        self.peak_shared_gpu_mem_mib: float | None = None
        self.peak_host_rss_mib: float = 0.0
        self.samples: int = 0
        self.dedicated_samples: int = 0
        self.shared_samples: int = 0
        self.monitor_error: str | None = None

    def add_pid(self, pid: int) -> None:
        with self._lock:
            self._pids.add(pid)

    def remove_pid(self, pid: int) -> None:
        with self._lock:
            self._pids.discard(pid)

    def __enter__(self) -> "ResourceMonitor":
        if sys.platform != "win32":
            self.monitor_error = "typeperf GPU counters require Windows"
            return self
        snap = _parse_typeperf_snapshot()
        selected = _select_adapter_luid(snap, self._requested_luid)
        if selected is not None:
            self.target_luid = selected
            self.baseline_dedicated_vram_mib = snap[selected].get("dedicated_mib")
            self.baseline_shared_gpu_mem_mib = snap[selected].get("shared_mib")
            self.peak_dedicated_vram_mib = self.baseline_dedicated_vram_mib
            self.peak_shared_gpu_mem_mib = self.baseline_shared_gpu_mem_mib
        else:
            self.monitor_error = (
                f"Requested adapter {self._requested_luid!r} not found in typeperf snapshot"
                if self._requested_luid
                else "No GPU adapter found in initial typeperf snapshot"
            )
            return self

        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=3)
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _poll_rss(self) -> None:
        with self._lock:
            pids = list(self._pids)
        total_rss = 0.0
        for pid in pids:
            rss = get_process_rss_mib(pid)
            if rss is not None:
                total_rss += rss
        if total_rss > self.peak_host_rss_mib:
            self.peak_host_rss_mib = total_rss

    def _run(self) -> None:
        try:
            self._proc = subprocess.Popen(
                [
                    "typeperf",
                    "-si",
                    str(max(1, int(round(self.interval_sec)))),
                    r"\GPU Adapter Memory(*)\Dedicated Usage",
                    r"\GPU Adapter Memory(*)\Shared Usage",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            self.monitor_error = f"Failed to start typeperf: {exc}"
            return
        ded_col: int | None = None
        shr_col: int | None = None

        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            line = line.strip()
            if not line.startswith('"'):
                continue
            row = next(csv.reader(io.StringIO(line)))
            if ded_col is None:
                for idx, col in enumerate(row):
                    low = col.lower()
                    if self.target_luid and self.target_luid not in low:
                        continue
                    if "dedicated usage" in low:
                        ded_col = idx
                    elif "shared usage" in low:
                        shr_col = idx
                continue

            valid_val = False
            if ded_col is not None and ded_col < len(row):
                try:
                    ded_mib = float(row[ded_col]) / (1024.0 * 1024.0)
                    if self.peak_dedicated_vram_mib is None or ded_mib > self.peak_dedicated_vram_mib:
                        self.peak_dedicated_vram_mib = ded_mib
                    self.dedicated_samples += 1
                    valid_val = True
                except ValueError:
                    pass
            if shr_col is not None and shr_col < len(row):
                try:
                    shr_mib = float(row[shr_col]) / (1024.0 * 1024.0)
                    if self.peak_shared_gpu_mem_mib is None or shr_mib > self.peak_shared_gpu_mem_mib:
                        self.peak_shared_gpu_mem_mib = shr_mib
                    self.shared_samples += 1
                    valid_val = True
                except ValueError:
                    pass
            if valid_val:
                self.samples += 1
            self._poll_rss()

    def summary(self) -> dict[str, Any]:
        ded_ok = (
            self.dedicated_samples > 0
            and self.baseline_dedicated_vram_mib is not None
            and self.peak_dedicated_vram_mib is not None
        )
        shr_ok = (
            self.shared_samples > 0
            and self.baseline_shared_gpu_mem_mib is not None
            and self.peak_shared_gpu_mem_mib is not None
        )
        telemetry_ok = bool(ded_ok and shr_ok and self.target_luid is not None and self.monitor_error is None)

        err = self.monitor_error
        if err is None and not telemetry_ok:
            if not ded_ok and not shr_ok:
                err = "No valid GPU counter samples captured"
            elif not shr_ok:
                err = "Shared GPU memory counter missing or unsampled"
            elif not ded_ok:
                err = "Dedicated GPU memory counter missing or unsampled"

        base_ded = self.baseline_dedicated_vram_mib if ded_ok else None
        peak_ded = self.peak_dedicated_vram_mib if ded_ok else None
        base_shr = self.baseline_shared_gpu_mem_mib if shr_ok else None
        peak_shr = self.peak_shared_gpu_mem_mib if shr_ok else None

        return {
            "telemetry_available": telemetry_ok,
            "dedicated_telemetry_available": ded_ok,
            "shared_telemetry_available": shr_ok,
            "monitor_error": err,
            "adapter_luid": self.target_luid,
            "total_vram_mib": round(self.total_vram_mib, 2),
            "baseline_dedicated_vram_mib": round(base_ded, 2) if base_ded is not None else None,
            "peak_dedicated_vram_mib": round(peak_ded, 2) if peak_ded is not None else None,
            "delta_vram_mib": round(max(0.0, peak_ded - base_ded), 2) if (ded_ok and peak_ded is not None and base_ded is not None) else None,
            "min_free_vram_mib": round(self.total_vram_mib - peak_ded, 2) if (ded_ok and peak_ded is not None) else None,
            "baseline_shared_gpu_mem_mib": round(base_shr, 2) if base_shr is not None else None,
            "peak_shared_gpu_mem_mib": round(peak_shr, 2) if peak_shr is not None else None,
            "delta_shared_gpu_mem_mib": round(max(0.0, peak_shr - base_shr), 2) if (shr_ok and peak_shr is not None and base_shr is not None) else None,
            "peak_host_rss_mib": round(self.peak_host_rss_mib, 2),
            "samples": self.samples,
            "dedicated_samples": self.dedicated_samples,
            "shared_samples": self.shared_samples,
        }
