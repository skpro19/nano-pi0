"""Sample host-wide Linux and NVIDIA resource usage during a benchmark."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import subprocess
from threading import Event
import time


def _cpu_ticks() -> dict[str, tuple[int, int]]:
    """Read total and idle ticks for each logical CPU, excluding the aggregate row."""
    ticks = {}
    for line in Path('/proc/stat').read_text().splitlines():
        if not line.startswith('cpu'):
            continue
        name, *fields = line.split()
        if name == 'cpu':
            continue
        # Guest ticks already count toward user/nice; iowait is idle time.
        counters = list(map(int, fields[:8]))
        ticks[name] = (sum(counters), counters[3] + counters[4])
    if not ticks:
        raise ValueError('No per-core counters in /proc/stat')
    return ticks


def _cpu_percent(*, previous: dict, current: dict) -> dict[str, float | None]:
    """Leave newly online cores and intervals without clock ticks unmeasured."""
    usage = {}
    for name, (total, idle) in current.items():
        old_total, old_idle = previous.get(name, (total, idle))
        elapsed = total - old_total
        usage[name] = 100 * (elapsed - (idle - old_idle)) / elapsed if elapsed > 0 else None
    return usage


def _ram_mib() -> tuple[float, float]:
    """Count reclaimable memory as available using the kernel's estimate."""
    memory = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith(('MemTotal:', 'MemAvailable:')):
            name, value, unit = line.split()
            if unit != 'kB':
                raise ValueError(f'Unexpected /proc/meminfo unit: {unit}')
            memory[name] = int(value) / 1024
    total = memory['MemTotal:']
    return total - memory['MemAvailable:'], total


def _gpus() -> list[dict[str, int]]:
    """Query all visible GPUs in one bounded subprocess."""
    output = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used,memory.total',
        '--format=csv,noheader,nounits',
    ], text=True, timeout=5)
    gpus = []
    for row in output.splitlines():
        index, utilization, used, total = map(int, row.split(','))
        gpus.append({
            'index': index, 'utilization_percent': utilization,
            'memory_used_mib': used, 'memory_total_mib': total,
        })
    if not gpus:
        raise ValueError('nvidia-smi returned no GPUs')
    return gpus


def _monitor(*, samples: list[dict], stop: Event) -> None:
    """Take one sample even for short runs, then aim for one start per second."""
    previous = _cpu_ticks()
    while True:
        started = time.perf_counter()
        # Retry transient NVIDIA driver/query failures, never substitute zeroes.
        for attempt in range(3):
            try:
                gpus = _gpus()
                break
            except (subprocess.SubprocessError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(0.2)
        current = _cpu_ticks()
        used, total = _ram_mib()
        samples.append({
            'time': started,
            'cpu_percent': _cpu_percent(previous=previous, current=current),
            'ram_used_mib': used,
            'ram_total_mib': total,
            'gpus': gpus,
        })
        previous = current
        if stop.wait(max(0, started + 1 - time.perf_counter())):
            return


@contextmanager
def sample_resources() -> Iterator[list[dict]]:
    """Yield live JSON samples and join the monitor on exit, surfacing probe failures."""
    samples = []
    stop = Event()
    with ThreadPoolExecutor(max_workers=1) as executor:
        monitor = executor.submit(_monitor, samples=samples, stop=stop)
        try:
            yield samples
        except BaseException as error:
            # Preserve the benchmark traceback if both tasks failed.
            stop.set()
            if failure := monitor.exception():
                error.add_note(f'Resource monitoring also failed: {failure!r}')
            raise
        else:
            stop.set()
            monitor.result()
