from pathlib import Path

from mission_control.machine_stats import (
    MachineStats, cpu_percent, read_cpu_times, read_gpu_percent, read_memory, read_temperatures,
)

MEMINFO = """MemTotal:        8192000 kB
MemFree:         2000000 kB
MemAvailable:    6144000 kB
SwapTotal:       2048000 kB
SwapFree:        1024000 kB
"""


def proc_stat(*cores):
    """cores: (user, idle) jiffies per core. The overall line is their sum."""
    user, idle = sum(c[0] for c in cores), sum(c[1] for c in cores)
    lines = [f"cpu  {user} 0 0 {idle} 0 0 0 0 0 0"]
    lines += [f"cpu{i} {u} 0 0 {d} 0 0 0 0 0 0" for i, (u, d) in enumerate(cores)]
    return "\n".join(lines + ["intr 1 2 3", "ctxt 4"]) + "\n"


def fake_root(tmp_path: Path, stat: str) -> Path:
    (tmp_path / "proc").mkdir(exist_ok=True)
    (tmp_path / "proc/stat").write_text(stat)
    (tmp_path / "proc/meminfo").write_text(MEMINFO)
    for index, (kind, millic) in enumerate(
        [("CPU-therm", "53187"), ("GPU-therm", "55375"), ("CV0-therm", "-256000"), ("tj", "x")]
    ):
        zone = tmp_path / f"sys/class/thermal/thermal_zone{index}"
        zone.mkdir(parents=True, exist_ok=True)
        (zone / "type").write_text(kind + "\n")
        (zone / "temp").write_text(millic + "\n")
    return tmp_path


def test_cpu_times_stop_at_the_last_cpu_line(tmp_path):
    root = fake_root(tmp_path, proc_stat((10, 90), (30, 70)))
    assert read_cpu_times(str(root)) == [(40, 200), (10, 100), (30, 100)]


def test_cpu_percent_between_snapshots():
    before = [(40, 200), (10, 100), (30, 100)]
    after = [(140, 400), (110, 200), (30, 200)]
    assert cpu_percent(before, after) == [50.0, 100.0, 0.0]
    assert cpu_percent(before, before) == [None, None, None]
    assert cpu_percent(before, after[:2]) == [], "a core went offline"


def test_memory_uses_mem_available(tmp_path):
    root = fake_root(tmp_path, proc_stat((0, 1)))
    assert read_memory(str(root)) == {
        "ram_used_mib": 2000, "ram_total_mib": 8000, "swap_used_mib": 1000, "swap_total_mib": 2000,
    }


def test_temperatures_skip_unused_and_unreadable_zones(tmp_path):
    root = fake_root(tmp_path, proc_stat((0, 1)))
    assert read_temperatures(str(root)) == {"CPU": 53.2, "GPU": 55.4}


def test_gpu_load_is_in_tenths_of_a_percent(tmp_path):
    (tmp_path / "load").write_text("521\n")
    assert read_gpu_percent(str(tmp_path / "load")) == 52.1
    assert read_gpu_percent(str(tmp_path / "missing")) is None


def test_sample_covers_the_time_since_the_last_sample(tmp_path):
    root = fake_root(tmp_path, proc_stat((10, 90), (30, 70)))
    stats = MachineStats(root=str(root), gpu_load_path=str(tmp_path / "missing"))
    (root / "proc/stat").write_text(proc_stat((110, 90), (30, 170)))
    sample = stats.sample()
    assert sample["cpu_percent"] == 50.0
    assert sample["cpu_cores"] == [100.0, 0.0]
    assert sample["gpu_percent"] is None
    assert sample["load_average"] is None
    assert sample["ram_used_mib"] == 2000
    assert sample["temperatures"] == {"CPU": 53.2, "GPU": 55.4}


def test_sample_on_this_machine():
    sample = MachineStats().sample()
    assert sample["ram_total_mib"] > 0
    assert len(sample["load_average"]) == 3
