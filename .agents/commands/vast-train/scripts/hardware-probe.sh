#!/usr/bin/env bash
# Structured probe. Missing cgroup information is an error, not unlimited capacity.
set -euo pipefail
export LC_ALL=C
/opt/conda/bin/python - <<'PY'
import json
import os
from pathlib import Path
import subprocess


def output(args) -> str:
    return subprocess.check_output(args, text=True, timeout=30).strip()


def hierarchy(*, controller: str, memberships: str, mounts: str):
    """Map this process's membership to its widest visible cgroup mount."""
    # Hybrid systems may attach one controller to v1 and the other to v2.
    paths = {}
    for record in memberships.splitlines():
        _, controllers, path = record.split(':', 2)
        for name in controllers.split(','):
            paths[name] = Path(path)
    v2 = controller not in paths
    member = paths['' if v2 else controller]
    if not member.is_absolute() or '..' in member.parts:
        raise RuntimeError(f'Unreachable {controller} cgroup')

    candidates = []
    for record in mounts.splitlines():
        fields, filesystem = record.split(' - ', 1)
        kind, _, options = filesystem.split()[:3]
        if v2 and kind != 'cgroup2':
            continue
        if not v2 and (kind != 'cgroup' or controller not in options.split(',')):
            continue
        root, mount = map(Path, fields.split()[3:5])
        if member.is_relative_to(root):
            candidates.append((len(root.parts), mount, member.relative_to(root)))
    if not candidates:
        raise RuntimeError(f'No matching mount for {controller} cgroup')
    _, mount, relative = min(candidates)
    current = mount / relative
    if not current.is_dir():
        raise RuntimeError(f'Missing process cgroup: {current}')
    directories = [current]
    while current != mount:
        current = current.parent
        directories.append(current)
    return v2, directories


def limits(*, controller: str, memberships: str, mounts: str):
    """Read every applicable limit, keeping each CPU quota with its own period."""
    v2, directories = hierarchy(controller=controller, memberships=memberships, mounts=mounts)
    found = False
    for directory in directories:
        limit = directory / f'{controller}.max'
        # A v2 parent can enforce a limit without delegating that controller.
        if v2 and not limit.exists():
            continue
        found = True
        if controller == 'memory':
            if not v2:
                limit = directory / 'memory.limit_in_bytes'
            value = limit.read_text().strip()
            if value != 'max':
                yield int(value)
        elif v2:
            quota, period = limit.read_text().split()
            if quota != 'max':
                yield int(quota) / int(period)
        else:
            quota = int((directory / 'cpu.cfs_quota_us').read_text())
            period = int((directory / 'cpu.cfs_period_us').read_text())
            if quota != -1:
                yield quota / period
    if not found:
        raise RuntimeError(f'Cannot locate {controller} limits for this process')


def probe_gpu():
    """Measure pinned host-to-device throughput and sample the negotiated link under load."""
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one CUDA device is required')
    size = 64 * 1024**2
    host = torch.zeros(size, dtype=torch.uint8, pin_memory=True)
    device = torch.empty_like(host, device='cuda')
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    # Warm up the link, then queue enough traffic to keep it awake during nvidia-smi.
    for _ in range(32):
        device.copy_(host, non_blocking=True)
    torch.cuda.synchronize()
    copies = 256
    start.record()
    for _ in range(copies):
        device.copy_(host, non_blocking=True)
    end.record()
    query = ('name,memory.total,power.limit,pcie.link.gen.current,pcie.link.width.current,'
             'clocks_throttle_reasons.hw_thermal_slowdown,clocks_throttle_reasons.hw_power_brake_slowdown,'
             'clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.sw_power_cap')
    row = output(['nvidia-smi', '--query-gpu=' + query, '--format=csv,noheader,nounits'])
    torch.cuda.synchronize()
    bandwidth = size * copies / (start.elapsed_time(end) * 1_000_000)
    name, memory, power, gen, width, thermal, brake, sw_thermal, cap = map(str.strip, row.split(','))
    return dict(name=name, memory_mib=float(memory), power_watts=float(power), pcie_gen=int(gen),
                pcie_width=int(width), pcie_h2d_gbps=bandwidth, thermal_slowdown=thermal,
                power_brake_slowdown=brake, sw_thermal_slowdown=sw_thermal, sw_power_cap=cap)


def main():
    """Report resources available to the current remote process."""
    allowed = os.sched_getaffinity(0)
    cores = set()
    for line in output(['lscpu', '-p=CPU,CORE,SOCKET,ONLINE']).splitlines():
        if line.startswith('#'):
            continue
        cpu, core, socket, online = line.split(',')
        if int(cpu) in allowed and online == 'Y':
            cores.add((int(core), int(socket)))
    model = next(line.split(':', 1)[1].strip() for line in output(['lscpu']).splitlines()
                 if line.startswith('Model name:'))
    memberships = Path('/proc/self/cgroup').read_text()
    mounts = Path('/proc/self/mountinfo').read_text()
    cpu_quota = min(limits(controller='cpu', memberships=memberships, mounts=mounts), default=None)
    visible_memory = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
                          if line.startswith('MemTotal:'))
    memory_limits = limits(controller='memory', memberships=memberships, mounts=mounts)
    memory_bytes = min([visible_memory, *memory_limits])
    disk = os.statvfs('/workspace')
    print(json.dumps(dict(cpu_model=model, physical_cores=len(cores), logical_cpus=len(allowed),
                          cpu_quota=cpu_quota, memory_bytes=memory_bytes,
                          workspace_available_bytes=disk.f_bavail * disk.f_frsize, gpus=[probe_gpu()])))


if __name__ == '__main__':
    main()
PY
