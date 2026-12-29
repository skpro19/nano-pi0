"""Explicit post-launch controls. Only the watcher owns terminal cleanup."""

import fcntl
import json
import os
from pathlib import Path
import re
import shlex

from setup_run import ensure_watcher
from ssh_endpoint import candidates
from workflow_common import Blocked, Journal, REPO, digest, instances, safe_value, ssh_args


# Run under the remote launch lock. The runner's TERM trap stops its own training
# group and publishes failure; never synthesize a marker or kill a tmux session.
REMOTE_CONTROL = r'''
import hashlib
import os
from pathlib import Path
import re
import signal
import subprocess
import sys


def require(condition):
    if not condition:
        raise SystemExit(2)


action, commit, checksum, run_name = sys.argv[1:]
state = Path('.vast-train/state')
require(subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() == commit)
require(hashlib.sha256(Path('.vast-train/train-config.yaml').read_bytes()).hexdigest() == checksum)
if run_name:
    require((state / 'run-name').read_text().strip() == run_name)

if action == 'recover-retained':
    require((state / 'completed').read_text().strip() == 'succeeded 0')
    require(not (state / 'failed').exists())
    require(subprocess.run(['tmux', 'has-session', '-t', '=train'], capture_output=True).returncode == 1)
    print('completed')
    raise SystemExit(0)

if any((state / marker).exists() for marker in ('completed', 'failed')):
    require(action == 'recover')
    print('terminal')
    raise SystemExit(0)

# A restored watcher can reconcile a driver lost before SSH dispatch. It must
# independently acquire both launch locks and recheck these markers first.
if action == 'recover' and not any((state / marker).exists() for marker in (
        'runner-requested', 'run-status', 'train-pane', 'runner-pid')):
    require(not run_name)
    print('unstarted')
    raise SystemExit(0)

require((state / 'run-status').read_text().strip() == 'running')
require((state / 'runner-requested').is_file())
pane = (state / 'train-pane').read_text().strip()
require(re.fullmatch(r'train \$[0-9]+ %[0-9]+ [1-9][0-9]*', pane))
pid = int(pane.split()[-1])
# Pin the process before checking tmux and /proc so a recycled PID cannot
# receive the signal even if the runner exits between validation and delivery.
handle = os.pidfd_open(pid)
current = subprocess.check_output([
    'tmux', 'list-panes', '-s', '-t', '=train', '-F',
    '#{session_name} #{session_id} #{pane_id} #{pane_pid}'], text=True)
require(current.splitlines() == [pane])
runner = b'/workspace/nano-pi0/.agents/commands/vast-train/scripts/runner.sh'
require(Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0') == [b'bash', runner, b''])
child = int((state / 'runner-pid').read_text())
require(child > 1 and os.getpgid(child) == child)
require(int(Path(f'/proc/{child}/stat').read_text().rsplit(')', 1)[1].split()[1]) == pid)
if action == 'stop':
    require(not any((state / marker).exists() for marker in ('completed', 'failed')))
    signal.pidfd_send_signal(handle, signal.SIGTERM)
    print('interrupted')
else:
    print('running')
'''


def watcher_status(*, directory: Path, identity: int) -> str:
    """Distinguish an unlocked stale PID from a live owner or an ambiguous lock."""
    lock = directory / 'watcher.lock'
    try:
        with lock.open('rb') as file:
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return 'missing'
            except BlockingIOError:
                pass
    except FileNotFoundError:
        return 'missing'
    except OSError:
        return 'unknown'
    try:
        pid = int((directory / 'watcher.pid').read_text())
        proc = Path(f'/proc/{pid}')
        expected = ['bash', str(directory / 'watcher.sh'), str(directory), '']
        if ((directory / 'watcher.initialized').read_text().strip() == f'{pid} {identity}'
                and (proc / 'cmdline').read_bytes().split(b'\0') == [os.fsencode(arg) for arg in expected]
                and (proc / 'fd/8').samefile(lock)
                and re.search(r'lock:\s+\d+: FLOCK\s+ADVISORY\s+WRITE ', (proc / 'fdinfo/8').read_text())):
            return 'live'
    except (ValueError, OSError):
        pass
    return 'unknown'


def local_status(*, directory: Path, state: dict) -> dict:
    """Report local evidence separately from the last saved driver state."""
    identity = state.get('instance_id')
    status = {'directory': str(directory), 'status': state.get('status'),
              'driver_status': state.get('driver_status'), 'instance_id': identity,
              'training_launch_requested': state.get('training_launch_requested') is True,
              'watcher': 'not_started', 'remote_run_name': state.get('remote_run_name')}
    if state.get('attempts'):
        last = state['attempts'][-1]
        status['last_attempt'] = {key: last.get(key) for key in ('status', 'instance_id', 'rejected')}
    if state.get('failure_cleanup'):
        status['failure_cleanup'] = state['failure_cleanup']
    if type(identity) is int and identity > 0:
        root = REPO / f'.vast-train-local/nano-pi0-{identity}'
        status['watcher'] = watcher_status(directory=root, identity=identity)
        report = root / 'report.txt'
        if report.is_file():
            status['report'] = str(report)
            for line in report.read_text().splitlines():
                key, _, value = line.partition(': ')
                if key in {'outcome', 'final_cleanup_status'}:
                    status[key] = value
    return status


def validate_run(*, directory: Path, state: dict, journal: Journal) -> tuple[dict, dict]:
    """Bind the iteration, accepted rental, watcher snapshots and pinned SSH endpoint."""
    identity = state.get('instance_id')
    run = state.get('run')
    if (state.get('training_launch_requested') is not True or type(identity) is not int
            or identity <= 0 or not isinstance(run, dict) or run.get('instance_id') != identity):
        raise Blocked('Control requires recorded training launch intent and an exact instance')
    root = REPO / f'.vast-train-local/nano-pi0-{identity}'
    label = run.get('label')
    accepted = [item for item in state['attempts'] if item['status'] == 'accepted']
    endpoint = {'host': run['host'], 'port': run['port']}
    if (not isinstance(label, str) or not label.strip() or len(accepted) != 1
            or accepted[0]['instance_id'] != identity or accepted[0]['label'] != label
            or accepted[0]['ssh_endpoint'] != endpoint or run['run_dir'] != str(root)
            or run['known_hosts'] != str(root / 'known_hosts') or root.is_symlink()
            or not (root / 'known_hosts').stat().st_size):
        raise Blocked('Recorded rental or SSH identity is inconsistent')
    if (digest(root / 'setup.env') != state['setup_sha256']
            or digest(root / 'watcher.sh') != state['watcher_sha256']):
        raise Blocked('Watcher snapshots modified; refusing control')
    manifest = json.loads((directory / 'manifest.json').read_text())
    config = directory / manifest['config']
    # setup.env is generated by write_env; inspect it without executing shell code.
    setup = dict(entry.split('=', 1) for entry in shlex.split((root / 'setup.env').read_text()))
    expected = {'INSTANCE_ID': str(identity), 'INSTANCE_LABEL': label, 'SSH_HOST': run['host'],
                'SSH_PORT': str(run['port']), 'SSH_KNOWN_HOSTS': run['known_hosts'],
                'TRAIN_SESSION': 'train', 'WATCHER_ASSUME_STARTED': 'yes',
                'REMOTE_STATE': '/workspace/nano-pi0/.vast-train/state',
                'GIT_COMMIT': manifest['git_commit'], 'RESOLVED_CONFIG': str(config),
                'ITERATION_DIR': str(directory)}
    if (not expected.items() <= setup.items() or digest(config) != manifest['config_sha256']
            or not re.fullmatch('[0-9a-f]{40,64}', manifest['git_commit'])):
        raise Blocked('Watcher setup does not match this iteration')
    records = [record for record in instances(journal)
               if record['id'] == identity or record.get('label') == label]
    if (len(records) != 1 or records[0]['id'] != identity or records[0].get('label') != label
            or records[0].get('actual_status') != 'running' or endpoint not in candidates(records[0])):
        raise Blocked('Live Vast ID, label, status or SSH endpoint does not match the run')
    return run, manifest


def retained_report(*, path: Path, run: dict, commit: str) -> str:
    """Authorize only a matching watcher report that explicitly retained the rental."""
    if os.environ.get('DESTROY_ON_BACKUP_FAILURE') != 'yes' or path.is_symlink():
        raise Blocked('Watcher already reported; retained cleanup requires explicit authorization')
    expected = {
        'instance_id': str(run['instance_id']),
        'instance_label': run['label'],
        'pinned_commit': commit,
        'outcome': 'success',
        'destroy_on_backup_failure': 'no',
        'final_cleanup_status': 'refused_verification_failed',
    }
    text = path.read_text()
    lines = text.splitlines()
    for key, value in expected.items():
        matches = [line for line in lines if line.startswith(f'{key}:')]
        if matches != [f'{key}: {value}']:
            raise Blocked('Watcher report does not confirm this retained rental')
    return text


def control(*, action: str, directory: Path, state: dict, journal: Journal) -> None:
    """Mutations require the caller's driver lock; status never contacts a provider."""
    if action == 'status':
        print(json.dumps(safe_value(local_status(directory=directory, state=state)), sort_keys=True))
        return
    if action not in {'recover', 'stop'}:
        raise Blocked('Unknown training control action')
    try:
        run, manifest = validate_run(directory=directory, state=state, journal=journal)
    except (KeyError, ValueError, TypeError, OSError) as error:
        raise Blocked('Missing or invalid saved run identity; refusing control') from error
    identity = run['instance_id']
    watcher = watcher_status(directory=Path(run['run_dir']), identity=identity)
    if watcher == 'unknown':
        raise Blocked('Cannot prove watcher lock ownership')
    report = Path(run['run_dir']) / 'report.txt'
    retained = None
    if report.exists():
        if action != 'recover' or watcher != 'missing':
            raise Blocked('Watcher already reported; refusing duplicate control')
        retained = retained_report(path=report, run=run, commit=manifest['git_commit'])
    if action == 'stop' and watcher != 'live':
        raise Blocked('No live watcher; recover it before requesting stop')
    command = 'cd /workspace/nano-pi0 && ' + shlex.join([
        'flock', '-w', '10', '.vast-train/state/launch.lock', '.venv/bin/python', '-I', '-',
        'recover-retained' if retained is not None else action,
        manifest['git_commit'], manifest['config_sha256'], state.get('remote_run_name') or ''])
    journal.event(kind=f'{action}_requested', instance_id=identity)
    result = journal.run(args=ssh_args(run=run, command=command), input_text=REMOTE_CONTROL,
                         timeout=45, sensitive=True)
    if action == 'stop':
        if result.stdout.strip() != 'interrupted':
            raise Blocked('Training interruption not acknowledged; outcome unknown')
        journal.event(kind='training_interruption_sent', instance_id=identity)
        print('Sent TERM to the verified runner. Only the watcher may perform terminal cleanup.')
        return
    if retained is not None:
        if result.stdout.strip() != 'completed':
            raise Blocked('Retained rental no longer has a confirmed completion marker')
    elif result.stdout.strip() not in {'running', 'terminal', 'unstarted'}:
        raise Blocked('Remote run not confirmed; refusing watcher recovery')
    if watcher == 'live':
        journal.event(kind='watcher_already_live', instance_id=identity)
        print(f'Watcher already live; remote state: {result.stdout.strip()}')
        return
    # The restored watcher independently probes the terminal marker before cleanup.
    ensure_watcher(journal=journal, state=state, retained=retained)
    journal.event(kind='watcher_recovered', instance_id=identity)
    print('Watcher restored; no training or backup sessions were launched.')
