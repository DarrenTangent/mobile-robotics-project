"""Load, memory and temperatures of the computer the dashboard runs on (the car's Jetson).

Standard library only: reads /proc and sysfs. Every reading is optional, so the dashboard
still runs on a laptop without a Jetson GPU or thermal zones.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# The Jetson GPU's load in tenths of a percent. On Orin, gpu.0 links to 17000000.ga10b.
GPU_LOAD_PATH = "/sys/devices/gpu.0/load"
MIN_VALID_CELSIUS = -40.0  # unused Orin zones (CV0-CV2) report -256 C

CpuTimes = List[Tuple[int, int]]  # (busy, total) jiffies: overall first, then each core


def read_cpu_times(root: str = "/") -> CpuTimes:
    times = []
    for line in Path(root, "proc/stat").read_text().splitlines():
        if not line.startswith("cpu"):
            break
        fields = [int(value) for value in line.split()[1:]]
        idle = fields[3] + (fields[4] if len(fields) > 4 else 0)  # idle + iowait
        total = sum(fields[:8])  # guest time is already counted in user and nice
        times.append((total - idle, total))
    return times


def cpu_percent(before: CpuTimes, after: CpuTimes) -> List[Optional[float]]:
    """Busy percent between two snapshots, overall first. None for a core with no elapsed
    time; an empty list if the core count changed (a core went offline)."""
    if len(before) != len(after):
        return []
    percents: List[Optional[float]] = []
    for (busy0, total0), (busy1, total1) in zip(before, after):
        elapsed = total1 - total0
        percents.append(round(100 * (busy1 - busy0) / elapsed, 1) if elapsed > 0 else None)
    return percents


def read_memory(root: str = "/") -> Dict[str, int]:
    """Used and total RAM and swap in MiB. Used RAM is total minus MemAvailable."""
    info = {}
    for line in Path(root, "proc/meminfo").read_text().splitlines():
        name, _, rest = line.partition(":")
        info[name] = int(rest.split()[0])  # kB
    mib = lambda kb: kb // 1024  # noqa: E731
    return {
        "ram_used_mib": mib(info["MemTotal"] - info.get("MemAvailable", info["MemFree"])),
        "ram_total_mib": mib(info["MemTotal"]),
        "swap_used_mib": mib(info.get("SwapTotal", 0) - info.get("SwapFree", 0)),
        "swap_total_mib": mib(info.get("SwapTotal", 0)),
    }


def read_gpu_percent(path: str = GPU_LOAD_PATH) -> Optional[float]:
    try:
        return round(int(Path(path).read_text()) / 10, 1)
    except (OSError, ValueError):
        return None


def read_temperatures(root: str = "/") -> Dict[str, float]:
    """Celsius per thermal zone, named by its type without the '-therm' suffix."""
    temperatures = {}
    for zone in sorted(Path(root, "sys/class/thermal").glob("thermal_zone*")):
        try:
            name = (zone / "type").read_text().strip()
            celsius = int((zone / "temp").read_text()) / 1000
        except (OSError, ValueError):
            continue
        if celsius > MIN_VALID_CELSIUS:
            name = name[: -len("-therm")] if name.endswith("-therm") else name
            temperatures[name] = round(celsius, 1)
    return temperatures


class MachineStats:
    """Samples the machine. CPU load needs two snapshots, so the first sample after
    construction covers the time since construction."""

    def __init__(self, root: str = "/", gpu_load_path: str = GPU_LOAD_PATH) -> None:
        self.root = root
        self.gpu_load_path = gpu_load_path
        self.cpu_times = read_cpu_times(root)

    def sample(self) -> Dict[str, Any]:
        cpu_times = read_cpu_times(self.root)
        percents = cpu_percent(self.cpu_times, cpu_times)
        self.cpu_times = cpu_times
        try:
            load = list(os.getloadavg()) if self.root == "/" else None
        except OSError:
            load = None
        return {
            "cpu_percent": percents[0] if percents else None,
            "cpu_cores": percents[1:],
            "load_average": None if load is None else [round(value, 2) for value in load],
            "gpu_percent": read_gpu_percent(self.gpu_load_path),
            **read_memory(self.root),
            "temperatures": read_temperatures(self.root),
        }
