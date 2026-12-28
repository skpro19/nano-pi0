"""Standalone BF16 probe streamed over SSH before remote project setup."""

import argparse
import json
import math
import statistics
import subprocess
import time


SIZE = 8192
BATCH = 32


def parse_args(*, argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--warmup', type=int, required=True)
    parser.add_argument('--duration', type=int, required=True)
    parser.add_argument('--interval-ms', type=int, required=True)
    return parser.parse_args(argv)


def summarize(values: list[float]) -> dict:
    """Retain the distribution of each measured quantity for inspection."""
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError('Empty or non-finite measurements')
    return dict(min=min(values), median=statistics.median(values), max=max(values),
                mean=statistics.mean(values))


def telemetry(raw: str) -> dict:
    """Require known thermal and power-brake states for every sample."""
    rows = [[field.strip() for field in line.split(',')] for line in raw.splitlines()]
    for row in rows:
        if len(row) != 7 or any(flag not in ('Active', 'Not Active') for flag in row[4:]):
            raise ValueError('Incomplete GPU telemetry')
    keys = ('clock_mhz', 'utilization_pct', 'power_watts', 'temperature_c')
    metrics = {key: summarize([float(row[i]) for row in rows]) for i, key in enumerate(keys)}
    return dict(metrics, samples=len(rows), thermal_slowdown=any('Active' in row[4:6] for row in rows),
                power_brake_slowdown=any(row[6] == 'Active' for row in rows))


def measure(*, warmup: int, duration: int, interval_ms: int) -> dict:
    """Sustain dense BF16 GEMMs while sampling GPU clocks and temperature independently."""
    import torch

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Expected exactly one BF16-capable CUDA device')
    a, b = [torch.randn((SIZE, SIZE), device='cuda', dtype=torch.bfloat16) for _ in range(2)]
    out = torch.empty_like(a)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    def batch() -> float:
        """Count two operations per multiply-add and convert CUDA milliseconds to TFLOPS."""
        start.record()
        for _ in range(BATCH):
            torch.mm(a, b, out=out)
        end.record()
        end.synchronize()
        return 2 * BATCH * SIZE**3 / (start.elapsed_time(end) * 1e9)

    before = time.monotonic()
    while time.monotonic() - before < warmup:
        batch()
    warmed = time.monotonic() - before
    fields = ('clocks.sm,utilization.gpu,power.draw,temperature.gpu,'
              'clocks_throttle_reasons.hw_thermal_slowdown,clocks_throttle_reasons.sw_thermal_slowdown,'
              'clocks_throttle_reasons.hw_power_brake_slowdown')
    command = ['nvidia-smi', '--query-gpu=' + fields, '--format=csv,noheader,nounits',
               '-lms', str(interval_ms)]
    rates = []
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as monitor:
        try:
            before = time.monotonic()
            while time.monotonic() - before < duration:
                rates.append(batch())
            elapsed = time.monotonic() - before
            if monitor.poll() is not None:
                raise RuntimeError('GPU telemetry stopped early')
        finally:
            monitor.terminate()
            try:
                raw, _ = monitor.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.communicate()
                raise
    return dict(telemetry(raw), warmup_seconds=warmed, duration_seconds=elapsed,
                batches=len(rates), bf16_tflops=summarize(rates))


if __name__ == '__main__':
    print(json.dumps(measure(**vars(parse_args())), allow_nan=False))
