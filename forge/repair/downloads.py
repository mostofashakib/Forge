"""Which of an agent's steps tried to get something over the network.

An agent repairing a published library sometimes tries to fetch the working
release. The sandbox has no network, so it fails, and the step is still no
example to learn from. This reads the commands that ran, so a command that
only mentions `pip install` is not one. It reads recorded steps, so it also
covers attempts stored before it existed.

It does not follow a script the agent wrote to a file and then ran.
"""
from __future__ import annotations

import re
import shlex
from collections.abc import Iterator, Sequence

from forge.contracts.repair import AttemptStep

_HEREDOC = re.compile(r"""<<-?[ \t]*(['"]?)(\w+)\1([^\n]*)\n((?:.*?\n)??)[ \t]*\2[ \t]*(?=\n|$)""", re.DOTALL)
_TOKEN = re.compile(
    r"""(?P<comment>\#[^\n]*)
      | (?P<end>[;|&()`\n]+)
      | (?P<word>(?:'[^']*' | "(?:\\.|[^"\\])*" | \\. | [^\s;|&()`'"\\])+)""",
    re.DOTALL | re.VERBOSE,
)
_ASSIGNMENT = re.compile(r"\w+=")
# Words that stand before the command they run, and what they take themselves.
_LEADING = {"!", "{", "if", "then", "else", "elif", "while", "until", "do", "time", "timeout", "sudo", "env", "nohup", "command", "exec"}
_LEADING_VALUE = re.compile(r"-|\d+(\.\d+)?[smhd]?$")

_SHELL = re.compile(r"(ba|da|z)?sh$")
_PYTHON = re.compile(r"python[\d.]*$")
_PIP = re.compile(r"pip[\d.]*$")
_PIP_VALUE_OPTIONS = {"-r", "--requirement", "-c", "--constraint", "-d", "--dest", "-t", "--target", "-e", "--editable"}
_LOCAL = (".", "/", "~")
_GIT_REMOTE = {"clone", "fetch", "pull", "ls-remote"}
_PYTHON_FETCH = re.compile(
    r"""\burl(open|retrieve)\s*\( | \b(requests|httpx)\.(get|post|request|stream|Session|Client)\s*\( | \bhttp\.client\b
      | \bpip3?["',\s]+(download|install)\b""",
    re.VERBOSE,
)


def download_steps(steps: Sequence[AttemptStep]) -> list[int]:
    """The index of every step that ran a command to fetch something. It says nothing about whether that worked."""
    return [index for index, step in enumerate(steps) if _fetches(step.args.get("command"))]


def _fetches(script: object) -> bool:
    return isinstance(script, str) and any(_is_fetch(words) for words in _commands(script))


def _commands(script: str) -> Iterator[list[str]]:
    """Each simple command as its words. A heredoc is the last word of the command that reads it."""
    joined = _HEREDOC.sub(lambda found: f" {shlex.quote(found[4])} {found[3]}", script.replace("\\\n", " "))
    words: list[str] = []
    for token in _TOKEN.finditer(joined):
        if token["word"]:
            words += shlex.split(token["word"])
        elif token["end"]:
            yield words
            words = []
    yield words


def _is_fetch(words: list[str]) -> bool:
    program, *args = _without_leading(words) or [""]
    name = program.rsplit("/", 1)[-1]
    if name in ("curl", "wget"):
        return any(not arg.startswith("-") for arg in args)
    if name == "git":
        return bool(args) and args[0] in _GIT_REMOTE
    if name == "uv" and args[:1] == ["pip"]:
        return _pip_fetches(args[1:])
    if _PIP.match(name):
        return _pip_fetches(args)
    if _SHELL.match(name):
        return any(_fetches(arg) for arg in args)
    if _PYTHON.match(name):
        return _pip_fetches(args[2:]) if args[:2] == ["-m", "pip"] else any(map(_PYTHON_FETCH.search, args))
    return False


def _without_leading(words: list[str]) -> list[str]:
    """The command itself, after assignments, keywords, and wrappers such as `timeout 30`."""
    led = False
    for index, word in enumerate(words):
        if word in _LEADING:
            led = True
        elif not (_ASSIGNMENT.match(word) or (led and _LEADING_VALUE.match(word))):
            return words[index:]
    return []


def _pip_fetches(args: list[str]) -> bool:
    """Whether pip was asked for something that is not already on the disk."""
    named = [
        arg for before, arg in zip(["", *args], args) if not arg.startswith("-") and before not in _PIP_VALUE_OPTIONS
    ]
    if named[:1] == ["index"]:
        return True
    return named[:1] in (["download"], ["install"], ["wheel"]) and any(not name.startswith(_LOCAL) for name in named[1:])
