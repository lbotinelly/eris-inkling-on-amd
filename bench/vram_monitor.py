"""Background Windows GPU dedicated/shared VRAM and host RSS monitor."""

from __future__ import annotations

import csv
import ctypes
import ctypes.wintypes
import io
import subprocess
import threading
import time
from typing import Any


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_psapi = ctypes.WinDLL("psapi", use_last_error=True)
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_PROCESS_VM_READ = 0x0010


def get_process_rss_mib(pid: int) -> float | None:
    """Return WorkingSetSize (RSS) in MiB for a Windows PID, or None if inaccessible."""
    handle = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION | _PROCESS_VM_READ, False, pid)
    if not handle:
        return None
    try:
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        if _psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return pmc.WorkingSetSize / (1024.0 * 1024.0)
        return None
    finally:
        _kernel32.CloseHandle(handle)


def _parse_typeperf_snapshot() -> dict[str, dict[str, float]]:
    """Run one-shot typeperf sample and return per-LUID dedicated/shared MiB."""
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


class ResourceMonitor:
    """Context-managed background sampler for GPU dedicated/shared VRAM and process RSS."""

    def __init__(self, total_vram_mib: float = 24560.0, interval_sec: float = 1.0) -> None:
        self.total_vram_mib = total_vram_mib
        self.interval_sec = interval_sec
        self._pids: set[int] = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[str] | None = None

        self.target_luid: str | None = None
        self.baseline_dedicated_vram_mib: float | None = None
        self.baseline_shared_gpu_mem_mib: float | None = None
        self.peak_dedicated_vram_mib: float = 0.0
        self.peak_shared_gpu_mem_mib: float = 0.0
        self.peak_host_rss_mib: float = 0.0
        self.samples: int = 0

    def add_pid(self, pid: int) -> None:
        with self._lock:
            self._pids.add(pid)

    def remove_pid(self, pid: int) -> None:
        with self._lock:
            self._pids.discard(pid)

    def __enter__(self) -> "ResourceMonitor":
        snap = _parse_typeperf_snapshot()
        if snap:
            # Pick the adapter with largest dedicated usage (discrete RX 7900 XTX vs DisplayLink).
            self.target_luid = max(snap.keys(), key=lambda k: snap[k].get("dedicated_mib", 0.0))
            self.baseline_dedicated_vram_mib = snap[self.target_luid].get("dedicated_mib", 0.0)
            self.baseline_shared_gpu_mem_mib = snap[self.target_luid].get("shared_mib", 0.0)
            self.peak_dedicated_vram_mib = self.baseline_dedicated_vram_mib
            self.peak_shared_gpu_mem_mib = self.baseline_shared_gpu_mem_mib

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
                # Header row
                for idx, col in enumerate(row):
                    low = col.lower()
                    if self.target_luid and self.target_luid not in low:
                        continue
                    if "dedicated usage" in low:
                        ded_col = idx
                    elif "shared usage" in low:
                        shr_col = idx
                continue

            if ded_col is not None and ded_col < len(row):
                try:
                    ded_mib = float(row[ded_col]) / (1024.0 * 1024.0)
                    if ded_mib > self.peak_dedicated_vram_mib:
                        self.peak_dedicated_vram_mib = ded_mib
                except ValueError:
                    pass
            if shr_col is not None and shr_col < len(row):
                try:
                    shr_mib = float(row[shr_col]) / (1024.0 * 1024.0)
                    if shr_mib > self.peak_shared_gpu_mem_mib:
                        self.peak_shared_gpu_mem_mib = shr_mib
                except ValueError:
                    pass
            self.samples += 1
            self._poll_rss()

    def summary(self) -> dict[str, Any]:
        base_ded = self.baseline_dedicated_vram_mib or 0.0
        base_shr = self.baseline_shared_gpu_mem_mib or 0.0
        return {
            "adapter_luid": self.target_luid,
            "total_vram_mib": round(self.total_vram_mib, 2),
            "baseline_dedicated_vram_mib": round(base_ded, 2),
            "peak_dedicated_vram_mib": round(self.peak_dedicated_vram_mib, 2),
            "delta_vram_mib": round(max(0.0, self.peak_dedicated_vram_mib - base_ded), 2),
            "min_free_vram_mib": round(self.total_vram_mib - self.peak_dedicated_vram_mib, 2),
            "baseline_shared_gpu_mem_mib": round(base_shr, 2),
            "peak_shared_gpu_mem_mib": round(self.peak_shared_gpu_mem_mib, 2),
            "delta_shared_gpu_mem_mib": round(max(0.0, self.peak_shared_gpu_mem_mib - base_shr), 2),
            "peak_host_rss_mib": round(self.peak_host_rss_mib, 2),
            "samples": self.samples,
        }
