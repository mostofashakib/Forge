"""Running a bounded local command and removing a container, for every disposable Docker container."""
from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass

from docker.errors import APIError, DockerException, NotFound

from forge.sandbox.errors import TransientSandboxError


def remove_container(client, container_id: str) -> None:
    """Remove the container. One that is gone, or on its way out, is not an error."""
    try:
        client.containers.get(container_id).remove(force=True)
    except NotFound:
        pass
    except APIError as exc:
        # 409: Docker is already removing it.
        if exc.status_code != 409:
            raise TransientSandboxError(f"could not remove container {container_id[:12]}: {exc}") from exc
    except DockerException as exc:
        raise TransientSandboxError(f"could not remove container {container_id[:12]}: {exc}") from exc


@dataclass(frozen=True)
class Finished:
    exit_code: int | None
    stdout: bytes
    stderr: bytes
    duration_s: float
    expired: bool
    overflowed: bool


def run_bounded(argv: list[str], stdin: bytes | None, deadline_s: float, max_bytes: int) -> Finished:
    """Run a local command, keeping at most `max_bytes` of each stream. It is killed past either bound."""
    started = time.monotonic()
    process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdin and process.stdout and process.stderr  # All three are pipes.
    stdin_pipe, stdout, stderr = process.stdin, process.stdout, process.stderr
    kept: dict[str, bytes] = {}
    overflowed = threading.Event()

    def drain(name: str, stream) -> None:
        content = stream.read(max_bytes + 1)
        kept[name] = content[:max_bytes]
        if len(content) > max_bytes:
            overflowed.set()
            process.kill()

    def feed() -> None:
        try:
            with stdin_pipe as pipe:
                pipe.write(stdin or b"")
        except BrokenPipeError:
            pass  # The command ended without reading. Its exit code says why.

    workers = [
        threading.Thread(target=drain, args=("stdout", stdout), daemon=True),
        threading.Thread(target=drain, args=("stderr", stderr), daemon=True),
        threading.Thread(target=feed, daemon=True),
    ]
    for worker in workers:
        worker.start()
    expired = False
    try:
        process.wait(deadline_s)
    except subprocess.TimeoutExpired:
        expired = True
        process.kill()
        process.wait()
    for worker in workers:
        worker.join()
    stdout.close()
    stderr.close()
    return Finished(
        process.returncode, kept["stdout"], kept["stderr"], time.monotonic() - started, expired, overflowed.is_set(),
    )
