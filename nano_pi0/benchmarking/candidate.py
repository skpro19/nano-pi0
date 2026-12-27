"""Immutable evaluation input for the follow-up suite, not a training initialization."""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/benchmark-followup.yaml'
SHA256 = '69ef42844400df41f667aa09ef19a11e80d06b11fc0f1f75fe6a69439d8ff349'
LOCAL_POLICY = ROOT / 'outputs/benchmark-policies' / f'{SHA256}.pt'
REMOTE_POLICY = Path('/workspace/nano-pi0/.vast-train/evaluation.pt')


def check_policy(path):
    """Reject a missing or changed candidate before provisioning or loading it."""
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError('Missing or changed benchmark evaluation checkpoint')
