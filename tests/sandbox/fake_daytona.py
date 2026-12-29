"""A Daytona v2 client whose sandboxes are folders on this machine. Its errors and result types are the SDK's own."""
from __future__ import annotations

import itertools
import subprocess
from types import SimpleNamespace

from daytona.v2 import errors
from daytona.v2.types import ListResult, NetworkPolicy, NetworkPolicyInfo, ProcessResult

from tests.sandbox.simulated import LocalMachine


class FakeDaytonaClient:
    def __init__(self) -> None:
        self.sandboxes: dict[str, FakeSandbox] = {}
        self.images = FakeImages()
        self.create_calls: list[dict] = []
        self.applies_network_policy = True
        self.create_error: Exception | None = None
        self._ids = itertools.count(1)

    def create(self, image, **options):
        self.create_calls.append({"image": image, **options})
        if self.create_error is not None:
            raise self.create_error
        sandbox = FakeSandbox(f"sbx_{next(self._ids)}", options, self.applies_network_policy)
        self.sandboxes[sandbox.id] = sandbox
        return sandbox

    def get(self, sandbox_id):
        if sandbox_id not in self.sandboxes:
            raise errors.NotFoundError("no such sandbox", status_code=404)
        return self.sandboxes[sandbox_id]

    def delete(self, sandbox_id):
        self.get(sandbox_id).machine.remove()
        del self.sandboxes[sandbox_id]

    def search(self, *, labels, cursor=None):
        found = [s for s in self.sandboxes.values() if labels.items() <= s.labels.items()]
        return ListResult(items=found, next_cursor=None)


class FakeImages:
    def __init__(self) -> None:
        self.source_ref: str | None = None

    def pull(self, ref, *, name):
        source = SimpleNamespace(type="registry", ref=self.source_ref or ref)
        return SimpleNamespace(id="img_1", name=name, status="ready", source=source)


class FakeSandbox:
    def __init__(self, sandbox_id: str, options: dict, applies_network_policy: bool) -> None:
        self.id = sandbox_id
        self.labels = options["labels"]
        self.image = SimpleNamespace(id="img_1", name="forge")
        self.cpu_max, self.memory_max_mib, self.disk_max_mib = (
            options["resources"].cpu_max, options["resources"].memory_max_mib, options["resources"].disk_max_mib,
        )
        self.machine = LocalMachine()
        self.fs = self.process = self
        self._env = options["env"]
        self._applied = applies_network_policy

    def refresh_data(self):
        pass

    def get_network_policy(self):
        policy = NetworkPolicy(version=1, block_all=True)
        return NetworkPolicyInfo(desired=policy, desired_revision=1, etag="e", applied=policy if self._applied else None)

    def write_bytes(self, path, content):
        target = self.machine.path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    def read_bytes(self, path, *, max_response_bytes):
        content = self.machine.path(path).read_bytes()
        if len(content) > max_response_bytes:
            raise errors.PayloadTooLargeError("too large", status_code=413)
        return content

    def run(self, *, argv, cwd="/", user, timeout, execution_timeout, env=None):
        if user == "root":
            # This machine's user stands in for root and for the owner a folder is given to.
            argv = [part.replace("chown", "true") for part in argv]
            argv = [str(self.machine.path(part)) if part.startswith("/tmp/") else part for part in argv]
            self.machine.path("/tmp").mkdir(exist_ok=True)
            env = {"COPYFILE_DISABLE": "1"}  # macOS tar adds its own metadata files otherwise.
        else:
            # The process limit would count every process of this machine's user.
            argv = argv[argv.index("forge-limits") + 2:]
        try:
            done = self.machine.run(argv, cwd, {**self._env, **(env or {})}, execution_timeout)
        except subprocess.TimeoutExpired:
            return ProcessResult(process_id="p", reason="timed_out")
        return ProcessResult(
            process_id="p", reason="exited", exit_code=done.returncode,
            stdout=done.stdout.decode(errors="replace"), stderr=done.stderr.decode(errors="replace"),
        )
