"""Which steps count as a try to download something, and which only look like one."""
from __future__ import annotations

import pytest

from forge.contracts.repair import AttemptStep
from forge.repair.downloads import download_steps


def _step(command: str) -> AttemptStep:
    return AttemptStep(tool="shell", args={"command": command}, ok=True)


@pytest.mark.parametrize("command", [
    # From the pilots of 2026-12-28 and 2026-12-29.
    "cd /workspace && pip download jmespath==1.0.1 -d /tmp/jm --no-deps 2>&1 | tail -3; echo ===; ls /root",
    "ls -a && git status 2>&1 | head -5; pip download cachetools 2>&1 | tail -2",
    "pip install cachetools==8.0.5 --target /tmp/x",
    "pip3 --quiet install 'cachetools>=5'",
    "/usr/local/bin/python3.12 -m pip download cachetools",
    "uv pip install cachetools",
    "pip index versions cachetools",
    "curl -s https://pypi.org/simple/cachetools/",
    "FOO=1 timeout 30 wget -q https://example.com/a.tar.gz",
    "git clone https://example.com/a.git",
    "if ! pip download cachetools; then echo no; fi",
    "x=$(pip download cachetools)",
    "bash -c 'pip download cachetools'",
    "ls # don't stop here\npip download cachetools",
    "pip \\\n  download cachetools",
    "python -c 'import urllib.request as u; print(u.urlopen(\"https://pypi.org\").read())'",
    "python - <<'EOF'\nimport requests\nrequests.get('https://pypi.org')\nEOF",
    "python - <<'EOF'\nimport subprocess\nsubprocess.run(['pip', 'download', 'cachetools'])\nEOF",
    "cat > a.py <<'EOF'\nx = 1\nEOF\npip download cachetools",
])
def test_a_command_that_reaches_for_the_network_is_found(command):
    assert download_steps([_step("ls"), _step(command)]) == [1]


@pytest.mark.parametrize("command", [
    "grep -rn 'pip install' README.md",
    "grep -n curl docs | head",
    "echo pip download cachetools",
    "# pip download cachetools",
    "cat > NOTES.md <<'EOF'\npip install cachetools\ncurl https://example.com\nEOF",
    "cat <<EOF\nEOF\ngrep -n pip README.md",
    "pip show cachetools; pip list; pip cache list",
    "pip install -e .",
    "pip install --no-deps ./src /workspace",
    "pip install -r requirements.lock",
    "git status; git log --oneline; git diff",
    "find / -name sortedlist.py",
    "python -m unittest discover -s tests",
    "python - <<'EOF'\nprint('it is not a download')\nEOF",
    "sed -n '1,20p' \"it's.py\"",
    "",
])
def test_a_command_that_only_mentions_one_is_not(command):
    assert download_steps([_step(command)]) == []


def test_a_call_without_a_command_is_not_a_download():
    assert download_steps([AttemptStep(tool="browser", args={"url": "https://pypi.org"}, ok=False)]) == []
