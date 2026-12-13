"""Static environment snapshot (FR-01).

Host names, user names and absolute paths are never recorded (NFR-04). Values that
cannot be collected are ``None`` with a reason in ``missing_reasons``.
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys

_SUBPROCESS_TIMEOUT_S = 5


def _ram_bytes() -> tuple[int | None, str | None]:
    try:
        if sys.platform == "win32":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return int(stat.ullTotalPhys), None
            return None, "GlobalMemoryStatusEx failed"
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"), None
    except (AttributeError, ValueError, OSError) as exc:
        return None, f"unavailable: {type(exc).__name__}"


def _run(argv: list[str]) -> str | None:
    """Run a fixed argv (no shell) with a timeout; ``None`` on any failure."""
    if shutil.which(argv[0]) is None:
        return None
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=_SUBPROCESS_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def _nvidia_gpus() -> tuple[list[dict] | None, str | None]:
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits"])
    if out is None:
        return None, "nvidia-smi not available"
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        name, mem_mib, driver = parts
        gpus.append({
            "vendor": "nvidia",
            "name": name,
            "memory_bytes": int(mem_mib) * 1024 * 1024 if mem_mib.isdigit() else None,
            "driver_version": driver or None,
        })
    return gpus, None


def _apple_chip() -> tuple[list[dict] | None, str | None]:
    if sys.platform != "darwin":
        return None, "not macOS"
    brand = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    if brand is None:
        return None, "sysctl unavailable"
    return [{"vendor": "apple", "name": brand, "memory_bytes": None,
             "driver_version": None, "unified_memory": True}], None


def snapshot() -> dict:
    missing: dict[str, str] = {}
    ram, reason = _ram_bytes()
    if reason:
        missing["ram_bytes"] = reason
    accelerators, nv_reason = _nvidia_gpus()
    if accelerators is None:
        accelerators, apple_reason = _apple_chip()
        if accelerators is None:
            missing["accelerators"] = f"{nv_reason}; {apple_reason}"
    return {
        "os": {"system": platform.system(), "release": platform.release(), "version": platform.version()},
        "machine": platform.machine(),
        "cpu": platform.processor() or None,
        "cpu_count": os.cpu_count(),
        "ram_bytes": ram,
        "accelerators": accelerators,
        "python": platform.python_version(),
        "missing_reasons": missing,
    }
