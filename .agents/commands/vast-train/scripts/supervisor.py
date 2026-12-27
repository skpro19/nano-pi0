"""Protect provisional rentals independently of the foreground driver's process group."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from create_request import OWNED_LABEL, verified_rejection
from provision import _read_receipt, _wait_for_created_instance, cleanup_unlaunched
from workflow_common import Blocked, Journal, atomic_write, instances, lock, write_json


def pending(state: dict) -> dict | None:
    """Require at most one unresolved attempt, always the latest one."""
    attempts = state['attempts']
    active = [item for item in attempts if item['status'] != 'removed']
    if not active:
        return None
    if (len(active) != 1 or active[0] is not attempts[-1]
            or active[0]['status'] not in {'create_requested', 'created', 'accepted'}
            or not OWNED_LABEL.fullmatch(active[0]['label'])):
        raise Blocked('Ambiguous attempt history; refusing lifecycle changes')
    return active[0]


def check_previous(*, root: Path, journal: Journal) -> None:
    """Never mutate older runs during preflight or race an outstanding create request."""
    from training_control import watcher_status

    records = None
    for path in sorted(root.glob('*/*/state.json')):
        if path.parent == journal.directory:
            continue
        state = json.loads(path.read_text())
        attempt = pending(state)
        if not attempt:
            continue
        if attempt['status'] == 'create_requested':
            raise Blocked(f'Unresolved create request: {path.parent}; inspect with /vast-recover')
        if records is None:
            records = instances(journal)
        identity = attempt['instance_id']
        matches = [r for r in records if r['id'] == identity or r.get('label') == attempt['label']]
        if not matches:
            continue
        if (len(matches) == 1 and matches[0]['id'] == identity and matches[0].get('label') == attempt['label']
                and state.get('training_launch_requested') is True
                and watcher_status(directory=root.parent / f'nano-pi0-{identity}', identity=identity) == 'live'):
            journal.progress(text=f'Existing watcher owns instance {identity}: {path.parent}')
            continue
        raise Blocked(f'Unresolved rental {identity}: {path.parent}; inspect with /vast-status before retrying')


def reconcile(*, directory: Path, state: dict, journal: Journal) -> None:
    """Under driver.lock, bind a durable receipt to exactly one pre-launch rental."""
    if state.get('training_launch_requested', False) is not False:
        raise Blocked('Launch intent recorded; only the training watcher owns cleanup')
    attempt = pending(state)
    if not attempt:
        return
    label = attempt['label']
    receipts = list((directory / 'combos/0000').rglob(f'create-{label}.json'))
    if len(receipts) != 1:
        raise Blocked('Missing or ambiguous creation receipt; no cleanup authorized')
    receipt = _read_receipt(path=receipts[0])
    if receipt['offer_id'] != attempt['offer']['id']:
        raise Blocked('Creation receipt does not match the selected offer')

    def save() -> None:
        write_json(path=directory / 'state.json', value=state)

    identity = receipt.get('instance_id')
    if (attempt['status'] == 'create_requested' and 'instance_id' not in attempt
            and verified_rejection(receipt)):
        records = instances(journal)
        journal.progress(text=f'Vast inventory: {len(records)} instance(s) on account')
        if any(r.get('label') == label for r in records):
            raise Blocked('Rejection conflicts with a live rental')
        attempt['status'] = 'removed'
        state['failure_cleanup'] = 'creation_rejected'
    else:
        if (receipt['outcome'] != 'created' or type(identity) is not int or identity <= 0
                or identity != attempt.get('instance_id', identity)):
            raise Blocked('Unknown or inconsistent create result; no cleanup authorized')
        if attempt['status'] == 'create_requested':
            # A receipt alone cannot prove provider visibility or safe absence.
            _wait_for_created_instance(journal=journal, attempt=attempt, identity=identity)
            save()
        state['failure_cleanup'] = cleanup_unlaunched(journal=journal, state=state, save=save)
    state['driver_status'] = 'interrupted'
    save()
    journal.event(kind='provisional_reconciled', instance_id=identity, cleanup=state['failure_cleanup'])
    from workflow import write_summary
    write_summary(directory=directory, manifest=json.loads((directory / 'manifest.json').read_text()), state=state)


def start_supervisor(journal: Journal) -> subprocess.Popen:
    """Require a detached, initialized watchdog before any create is authorized."""
    directory = journal.directory
    ready = directory / 'supervisor.ready'
    with (directory / 'supervisor.log').open('a') as output:
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(directory)],
                                   start_new_session=True, stdin=subprocess.DEVNULL, stdout=output, stderr=output)
    deadline = time.monotonic() + 10
    while process.poll() is None and time.monotonic() < deadline:
        if ready.is_file() and ready.read_text().strip() == str(process.pid):
            journal.event(kind='supervisor_ready', pid=process.pid)
            return process
        time.sleep(0.05)
    raise Blocked(f'Provisioning supervisor failed to initialize; see {directory / "supervisor.log"}')


def supervise(directory: Path) -> None:
    """The kernel releases the driver's exclusive lease even on SIGKILL or terminal loss."""
    journal = Journal(directory=directory)
    with lock(directory / 'supervisor.lock'), (directory / 'driver.lock').open('r') as lease:
        atomic_write(path=directory / 'supervisor.ready', text=str(os.getpid()))
        # A slow upload or stalled heartbeat must never authorize competing cleanup.
        fcntl.flock(lease, fcntl.LOCK_EX)
        state = json.loads((directory / 'state.json').read_text())
        if state.get('training_launch_requested') or not pending(state):
            return
        journal.event(kind='supervisor_reconciling')
        attempt = pending(state)
        if attempt['status'] == 'create_requested':
            # The isolated create helper may still be writing its atomic receipt.
            from policy import CREATE_SECONDS
            deadline = time.monotonic() + CREATE_SECONDS
            while not any(directory.glob(f"combos/0000/**/create-{attempt['label']}.json")):
                if time.monotonic() >= deadline:
                    break
                time.sleep(1)
        reconcile(directory=directory, state=state, journal=journal)


def parse_args(*, argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    return parser.parse_args(argv)


if __name__ == '__main__':
    os.umask(0o077)
    location = parse_args().directory
    try:
        supervise(location)
    except (Blocked, OSError, ValueError, TypeError, KeyError) as error:
        Journal(directory=location).event(kind='supervisor_blocked', reason=str(error))
        sys.exit(1)
