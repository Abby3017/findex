"""Measures time, memory, GPU load and energy of a run."""

import dataclasses
import resource
import subprocess
import sys
import threading
import time

import torch

_SAMPLE_SECONDS = 2.0


@dataclasses.dataclass(frozen=True)
class Usage:
    """What a block of work needed.

    GPU fields are None without an NVIDIA GPU.

    Attributes:
        seconds: Wall-clock time.
        cpu_memory_gb: Highest main memory of the process so far.
        gpu_memory_gb: Highest memory PyTorch allocated on the GPU.
        gpu_load_percent: Average GPU load.
        gpu_power_watts: Average GPU power draw.
        energy_wh: GPU energy, average power times time.
    """

    seconds: float
    cpu_memory_gb: float
    gpu_memory_gb: float | None
    gpu_load_percent: float | None
    gpu_power_watts: float | None
    energy_wh: float | None


def _read_gpu() -> tuple[float, float] | None:
    """Returns GPU load in percent and power in watts, or None."""
    command = [
        "nvidia-smi",
        "--query-gpu=utilization.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.run(
            command, capture_output=True, text=True, check=True, timeout=10
        ).stdout
        load, power = output.splitlines()[0].split(",")
        return float(load), float(power)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def _peak_cpu_memory_gb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes and macOS reports bytes.
    return peak / (1e9 if sys.platform == "darwin" else 1e6)


class UsageMeter:
    """Measures the work inside a `with` block.

    Example:
        with UsageMeter() as meter:
            do_work()
        print(meter.usage)
    """

    def __init__(self) -> None:
        self.usage: Usage | None = None
        self._samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._start = 0.0

    def _sample(self) -> None:
        while not self._stop.is_set():
            sample = _read_gpu()
            if sample is None:
                return
            self._samples.append(sample)
            self._stop.wait(_SAMPLE_SECONDS)

    def __enter__(self) -> "UsageMeter":
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._start = time.perf_counter()
        self._thread.start()
        return self

    def __exit__(self, *error: object) -> None:
        seconds = time.perf_counter() - self._start
        self._stop.set()
        self._thread.join()
        gpu_memory = load = power = energy = None
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.max_memory_allocated() / 1e9
        if self._samples:
            loads, powers = zip(*self._samples)
            load = sum(loads) / len(loads)
            power = sum(powers) / len(powers)
            energy = power * seconds / 3600
        self.usage = Usage(
            seconds=seconds,
            cpu_memory_gb=_peak_cpu_memory_gb(),
            gpu_memory_gb=gpu_memory,
            gpu_load_percent=load,
            gpu_power_watts=power,
            energy_wh=energy,
        )
