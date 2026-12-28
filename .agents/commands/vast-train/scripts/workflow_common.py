"""Shared, credential-safe I/O for local Vast workflows (standard library only)."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import codecs
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time

HELPERS = Path(__file__).resolve().parent
REPO = HELPERS.parents[3]
PROFILE = "toy-pickplace-backup"
REGION = "ap-south-1"
IMAGE = "pytorch/pytorch:2.6.0-cuda12.6-cudnn9-runtime"
BUCKET = "nano-pi0"
CHECKPOINT_BASE = "checkpoints"
RUNS_BASE = "runs"
DATASET_PATH = "datasets/libero_spatial"
GIT_URL = "https://github.com/skpro19/nano-pi0.git"
DEFAULT_BRANCH = "main"
LIBERO_URL = "https://github.com/Lifelong-Robot-Learning/LIBERO.git"
LIBERO_COMMIT = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
HEARTBEAT_SECONDS = 30


class Blocked(RuntimeError):
    """An ambiguous external state must not authorize a retry or cleanup."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def format_duration(seconds: float) -> str:
    """Keep short timings precise and long waits easy to read."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"
    return f"{minutes}m {seconds:02d}s"


# Track credentials read from .env without exporting them to unrelated subprocesses.
_wandb_secrets: set[str] = set()


def redact(text: str) -> str:
    """Strip signed URLs, authorization headers and known credentials before display or logging."""
    for secret in _wandb_secrets:
        text = text.replace(secret, "[redacted]")
    text = re.sub(r"(?i)https?://[^\s\"'<>]*\?[^\s\"'<>]*", "[redacted URL]", text)
    text = re.sub(r"(?i)(authorization[\"']?\s*[:=]\s*[\"']?)[^\r\n\"']+", r"\1[redacted]", text)
    text = re.sub(r"\bhf_[A-Za-z0-9_]{8,}\b", "[redacted]", text)
    text = re.sub(
        r"(?i)((?:AWS_[A-Z_]*(?:KEY|TOKEN)[A-Z_]*|VAST_API_KEY|WANDB_API_KEY|HF_TOKEN(?:_TRANSFER)?|"
        r"HUGGING_FACE_HUB_TOKEN|jupyter_token)[\"']?\s*[=:]\s*[\"']?)[^\s,\"']+",
        r"\1[redacted]", text)
    for key, value in os.environ.items():
        if value and len(value) >= 8 and (
                key.startswith("AWS_") and ("KEY" in key or "TOKEN" in key)
                or key in {"VAST_API_KEY", "WANDB_API_KEY", "HF_TOKEN", "HF_TOKEN_TRANSFER",
                           "HUGGING_FACE_HUB_TOKEN"}):
            text = text.replace(value, "[redacted]")
    return text


def safe_value(value: object) -> object:
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, list):
        return [safe_value(item) for item in value]
    if isinstance(value, dict):
        return {key: "[redacted]" if re.fullmatch(
            r"(?i)AWS_[A-Z_]*(?:KEY|TOKEN)[A-Z_]*|VAST_API_KEY|WANDB_API_KEY|HF_TOKEN(?:_TRANSFER)?|"
            r"HUGGING_FACE_HUB_TOKEN|jupyter_token|authorization", key)
                else safe_value(item) for key, item in value.items()}
    return value


def atomic_write_bytes(*, path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        Path(temporary).unlink(missing_ok=True)


def atomic_write(*, path: Path, text: str) -> None:
    atomic_write_bytes(path=path, content=text.encode("utf-8"))


def write_json(*, path: Path, value: dict) -> None:
    atomic_write(path=path, text=json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_env(*, path: Path, values: dict) -> None:
    atomic_write(path=path, text="".join(f"{key}={shlex.quote(str(value))}\n" for key, value in values.items()))


@contextmanager
def lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise Blocked(f"Another driver owns {path.parent}") from error
        yield


def capture_command(
    *,
    args: list[str],
    timeout: float,
    input_text: str | None,
    env: dict | None,
    on_output: Callable[[str], None] | None,
    on_heartbeat: Callable[[], None] | None = None) -> subprocess.CompletedProcess:
    """Stream complete lines safely, while retaining separate parseable outputs.

    Anonymous mode-600 temporary files avoid pipe deadlocks and keep sensitive
    stdin/output out of process arguments and persistent raw capture files.
    pread does not change the child's shared file offset.
    """
    with tempfile.TemporaryFile() as stdin, tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        stdin.write((input_text or "").encode())
        stdin.seek(0)
        process = subprocess.Popen(args, cwd=REPO, stdin=stdin, stdout=stdout, stderr=stderr,
                                   env=env, start_new_session=True)
        streams = [{"file": file, "offset": 0, "pending": "",
                    "decoder": codecs.getincrementaldecoder("utf-8")(errors="replace")}
                   for file in (stdout, stderr)]
        started = time.monotonic()
        next_heartbeat = started + HEARTBEAT_SECONDS

        def drain(*, final: bool = False) -> None:
            if on_output is None:
                return
            for stream in streams:
                while block := os.pread(stream["file"].fileno(), 65536, stream["offset"]):
                    stream["offset"] += len(block)
                    stream["pending"] += stream["decoder"].decode(block)
                    while "\n" in stream["pending"]:
                        line, stream["pending"] = stream["pending"].split("\n", 1)
                        on_output(line + "\n")
                if final:
                    stream["pending"] += stream["decoder"].decode(b"", final=True)
                    if stream["pending"]:
                        on_output(stream["pending"] + "\n")
                        stream["pending"] = ""

        try:
            while process.poll() is None:
                drain()
                if on_heartbeat is not None and time.monotonic() >= next_heartbeat:
                    on_heartbeat()
                    next_heartbeat = time.monotonic() + HEARTBEAT_SECONDS
                if time.monotonic() - started >= timeout:
                    raise subprocess.TimeoutExpired(args, timeout)
                time.sleep(0.1)
        finally:
            if process.poll() is None:
                # The isolated create helper has its own transport timeout. Killing it
                # after acceptance can lose the only receipt the supervisor can trust.
                if args[:2] == [sys.executable, str(HELPERS / 'create_request.py')]:
                    try:
                        process.wait(timeout=max(0, timeout - (time.monotonic() - started)))
                    except subprocess.TimeoutExpired:
                        pass  # Keep writing the receipt independently of the driver.
                else:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
            drain(final=True)
        output = os.pread(stdout.fileno(), os.fstat(stdout.fileno()).st_size, 0).decode(errors="replace")
        errors = os.pread(stderr.fileno(), os.fstat(stderr.fileno()).st_size, 0).decode(errors="replace")
        return subprocess.CompletedProcess(args, process.returncode, output, errors)


class Journal:
    def __init__(self, *, directory: Path) -> None:
        self.directory = directory
        self.started = time.monotonic()
        self.stage = "initializing"
        self.stage_started = None
        self.supervisor = None

    def require_supervisor(self) -> None:
        """Stop provisioning if the independent cleanup process has exited."""
        if self.supervisor is not None and self.supervisor.poll() is not None:
            raise Blocked('Provisioning supervisor exited; see supervisor.log')

    def progress(self, *, text: str) -> None:
        """Keep stdout available for the final workflow summary."""
        elapsed = int(time.monotonic() - self.started)
        minutes, seconds = divmod(elapsed, 60)
        print(f"[{minutes:02d}:{seconds:02d}] {redact(text)}", file=sys.stderr, flush=True)

    def finish_stage(self, *, outcome: str = "Finished") -> None:
        """Report a stage once, including the last stage before a terminal event."""
        if self.stage_started is None:
            return
        duration = format_duration(time.monotonic() - self.stage_started)
        self.stage_started = None
        message = f"{outcome}: {self.stage} ({duration})"
        self.log(text=message)
        self.progress(text=message)

    def set_stage(self, *, text: str) -> None:
        """Time each stage independently of the overall workflow clock."""
        self.finish_stage()
        self.stage = redact(text)
        self.stage_started = time.monotonic()
        self.log(text=f"Starting: {self.stage}")
        self.progress(text=f"Starting: {self.stage}")

    def event(self, *, kind: str, **fields) -> None:
        """Persist a sanitized event and close the active stage on driver exit."""
        if kind in {"driver_finished", "driver_interrupted", "driver_blocked"}:
            self.finish_stage(outcome=kind.removeprefix("driver_").capitalize())
        record = {"time": now(), "kind": kind, **fields}
        # Sanitize values before serialization so redaction cannot corrupt JSONL.
        text = json.dumps(safe_value(record), sort_keys=True)
        with (self.directory / "events.jsonl").open("a") as file:
            file.write(text + "\n")
            file.flush()
            os.fsync(file.fileno())
        self.log(text=text)
        if kind != "state_saved":
            identity = " ".join(f"{key}={fields[key]}" for key in ("instance_id",) if key in fields)
            self.progress(text=f"{kind.replace('_', ' ')} {identity}".rstrip())

    def log(self, *, text: str) -> None:
        with (self.directory / "driver.log").open("a") as file:
            file.write(f"[{now()}] {redact(text)}\n")

    def run(
        self,
        *,
        args: list[str],
        timeout: float = 60,
        input_text: str | None = None,
        log_path: Path | None = None,
        check: bool = True,
        sensitive: bool = False,
        env: dict | None = None,
        description: str | None = None,
        console_output: bool = True) -> subprocess.CompletedProcess:
        """Stream logged output unless local-only; sensitive output never leaves capture."""
        self.require_supervisor()
        # Never derive the description from argv or stdin; both may contain secrets.
        started = time.monotonic()
        command = redact(description or Path(args[0]).name)
        self.log(text=f"command started: {command}; timeout={timeout}s")
        self.progress(text=f"{command} started (timeout {format_duration(timeout)})")
        output_file = None
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            output_file = log_path.open("a")
            output_file.write(f"[{now()}] {command}: started\n")
            output_file.flush()

        def record_output(text: str) -> None:
            clean = redact(text)
            output_file.write(f"[{now()}] {clean}")
            output_file.flush()
            if console_output:
                print(clean, end="", file=sys.stderr, flush=True)

        def heartbeat() -> None:
            self.require_supervisor()
            elapsed = format_duration(time.monotonic() - started)
            self.progress(text=f"Still waiting for {command} ({elapsed} elapsed)")

        try:
            result = capture_command(args=args, timeout=timeout, input_text=input_text, env=env,
                                     on_output=record_output if output_file is not None and not sensitive else None,
                                     on_heartbeat=heartbeat)
            if output_file is not None:
                if sensitive:
                    output_file.write("[sensitive output omitted]\n")
                output_file.write(f"[{now()}] {command}: rc={result.returncode}\n")
        except (OSError, subprocess.TimeoutExpired):
            elapsed = format_duration(time.monotonic() - started)
            message = f"{command} unavailable/timed out after {elapsed}"
            self.log(text=message)
            self.progress(text=message)
            if output_file is not None:
                output_file.write(f"[{now()}] {message}\n")
            # TimeoutExpired includes the full command in its traceback.
            raise Blocked(f"{message}; external state is unknown") from None
        finally:
            if output_file is not None:
                output_file.close()
        elapsed = format_duration(time.monotonic() - started)
        self.log(text=f"command finished: {command}; rc={result.returncode}; elapsed={elapsed}")
        self.progress(text=f"{command} finished (exit {result.returncode}, {elapsed})")
        if check and result.returncode:
            raise Blocked(f"{command} failed (exit {result.returncode}); see local logs")
        return result


def load_vast_key(journal: Journal) -> None:
    if os.environ.get("VAST_API_KEY"):
        return
    stored = Path.home() / ".config/vastai/vast_api_key"
    key = stored.read_text().strip() if stored.is_file() else ""
    if not key and (REPO / ".env").is_file():
        result = journal.run(
            args=["bash", "-c", 'source "$1" >/dev/null 2>&1 || exit 1; printf "%s" "${VAST_API_KEY:-}"',
                  "vast-key", str(REPO / ".env")], sensitive=True, timeout=5,
            description="Read local Vast credentials")
        key = result.stdout.strip()
    if not key or any(character.isspace() for character in key):
        raise Blocked("VAST_API_KEY is missing/invalid in environment, CLI config, or .env")
    os.environ["VAST_API_KEY"] = key


def load_hf_token(journal: Journal) -> str:
    """Read HF_TOKEN_TRANSFER from the environment or local .env without logging it."""
    token = os.environ.get("HF_TOKEN_TRANSFER", "").strip()
    if not token and (REPO / ".env").is_file():
        result = journal.run(
            args=["bash", "-c", 'source "$1" >/dev/null 2>&1 || exit 1; '
                  'printf "%s" "${HF_TOKEN_TRANSFER:-}"', "hf-token", str(REPO / ".env")],
            sensitive=True, timeout=5, description="Read local Hugging Face credentials")
        token = result.stdout.strip()
    if not token or any(character.isspace() for character in token):
        raise Blocked("HF_TOKEN_TRANSFER is missing/invalid in environment or .env")
    return token


def load_wandb_key() -> str:
    """Read one literal key without executing .env or printing its contents."""
    key = os.environ.get("WANDB_API_KEY", "").strip()
    path = REPO / ".env"
    if not key and path.is_file():
        try:
            for line in path.read_text().splitlines():
                match = re.fullmatch(r"\s*(?:export\s+)?WANDB_API_KEY\s*=\s*(.*)", line)
                if match:
                    parts = shlex.split(match[1], comments=True)
                    key = parts[0] if len(parts) == 1 else ""
        except (OSError, ValueError):
            raise Blocked("Cannot read WANDB_API_KEY from .env") from None
    if not key or not key.isprintable() or any(char.isspace() for char in key):
        raise Blocked("WANDB_API_KEY is missing/invalid in environment or .env for W&B-enabled training")
    _wandb_secrets.add(key)
    return key


def instances(journal: Journal) -> list[dict]:
    load_vast_key(journal)
    result = journal.run(args=["vastai", "show", "instances", "--raw"], sensitive=True,
                         description="Check Vast instance status")
    try:
        records = json.loads(result.stdout)
        if not isinstance(records, list) or any(
                not isinstance(record, dict) or not isinstance(record.get("id"), int)
                or isinstance(record["id"], bool) for record in records):
            raise ValueError("Invalid instance list")
        if len({record["id"] for record in records}) != len(records):
            raise ValueError("Duplicate instance IDs")
        return records
    except (ValueError, TypeError) as error:
        raise Blocked("Vast returned malformed instance data; state is unknown") from error


def ssh_args(*, run: dict, command: str) -> list[str]:
    return ["ssh", "-o", f"UserKnownHostsFile={run['known_hosts']}", "-o", "StrictHostKeyChecking=yes",
            "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=3", "-p", str(run["port"]), f"root@{run['host']}", command]


def scp_args(*, run: dict, source: Path, destination: str) -> list[str]:
    return ["scp", "-o", f"UserKnownHostsFile={run['known_hosts']}", "-o", "StrictHostKeyChecking=yes",
            "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-P", str(run["port"]),
            str(source), f"root@{run['host']}:{destination}"]


def validate_branch(branch: str) -> str:
    """Accept branch names, never option strings or arbitrary Git revisions."""
    if (not isinstance(branch, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", branch)
            or branch == "HEAD" or branch.startswith("refs/") or ".." in branch or "//" in branch
            or any(part.startswith(".") or part.endswith(".lock") for part in branch.split("/"))
            or branch.endswith(("/", "."))):
        raise Blocked("Invalid Git branch name")
    return branch


def git_preflight(*, journal: Journal, expected: str | None = None,
                  branch: str = DEFAULT_BRANCH) -> str:
    args = ["bash", str(HELPERS / "git-preflight.sh"), "--branch", validate_branch(branch),
            "--remote-url", GIT_URL]
    if expected is not None:
        args += ["--expected-commit", expected]
    result = journal.run(args=args, timeout=120, log_path=journal.directory / "preflight.log",
                         description="Verify the selected Git branch and commit", console_output=False)
    sha = result.stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40,64}", sha):
        raise Blocked("Git preflight returned an invalid commit")
    return sha
