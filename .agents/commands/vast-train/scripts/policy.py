"""Provisioning budgets and ranking preferences; none relax an eligibility gate."""

import math

MAX_PRICE = 0.80
MAX_ATTEMPTS = 3
PROVISION_SECONDS = 20 * 60
CREATE_SECONDS = 120
CREATE_VISIBILITY_SECONDS = 60
STARTUP_SECONDS = 300
SSH_SECONDS = 120
GPU_QUARANTINE_SECONDS = 24 * 3600
COOLDOWN_SECONDS = {"startup": 3600, "hardware": 6 * 3600, "network": 3600}
SUCCESS_SECONDS = 7 * 24 * 3600

COMPUTE_WARMUP_SECONDS = 5
COMPUTE_DURATION_SECONDS = 20
COMPUTE_SAMPLE_INTERVAL_MS = 500
COMPUTE_MIN_SAMPLES = 35
COMPUTE_MIN_CLOCK_MHZ = 2200
COMPUTE_MIN_UTILIZATION_PCT = 95
COMPUTE_MIN_BF16_TFLOPS = 120
COMPUTE_MAX_TEMPERATURE_C = 85


def poll_seconds(*, status: str, elapsed: float) -> int:
    """Check new and nearly ready instances quickly; back off long image pulls."""
    if elapsed < 10 or status in {"starting", "booting"}:
        return 2
    if elapsed < 60 or status not in {"loading", "pulling", "downloading"}:
        return 5
    return 10


def ranking_key(*, offer: dict, cpu_rank: int, success: dict | None) -> tuple:
    """Compare hourly costs after small, capped discounts for stronger evidence."""
    price = float(offer["dph_total"])
    # A recent pass is useful but cannot justify an arbitrarily expensive rental.
    bonus = 0.0
    if success:
        bonus = (0.04 * success['success_rate']
                 + 0.01 * max(0, 1 - success['startup_seconds'] / STARTUP_SECONDS)
                 + 0.02 * min(success["upload_kbps"] / 10000, 1)
                 + 0.01 * max(0, 1 - success["latency_ms"] / 5000)
                 + 0.02 * min(success["pcie_gbps"] / 32, 1))
    bonus += (0.01 * (4 - cpu_rank)
              + 0.02 * min(float(offer["pcie_bw"]) / 32, 1)
              + 0.01 * min(float(offer["disk_bw"]) / 2000, 1)
              + 0.01 * min(float(offer["inet_down"]) / 2000, 1)
              + 0.01 * min(float(offer["inet_up"]) / 1000, 1)
              + 0.01 * min((float(offer["reliability"]) - 0.99) / 0.01, 1))
    # Prefer cheaper transfer rates, with a capped penalty for unknown fees.
    transfer = 0.0
    for key in ('inet_down_cost', 'inet_up_cost'):
        cost = float(offer.get(key, 0.05))
        transfer += min(cost, 0.05) if math.isfinite(cost) and cost >= 0 else 0.05
    return (round(price + transfer - bonus, 6), price, offer['machine_id'], offer['id'])
