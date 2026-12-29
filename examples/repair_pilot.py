"""Run repair tasks end to end and print what happened.

    FORGE_REPAIR_SANDBOX=docker python -m examples.repair_pilot --out pilot_out

With no agent named, three scripted agents play the three cases worth seeing:
a direct fix, a fix after a failed attempt, and a plausible fix the public
tests pass and the verifier does not. Their records say `scripted:`, so nobody
mistakes them for a model. Name a model to measure one instead:

    ... --agent ollama:qwen3.8:27b --rollouts 3 --task cache_replace --task query_zero

Everything is written under `--out`: a database of its own, and the dataset
exported twice, which must come out the same.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.app import models  # noqa: F401 (registers the tables)
from backend.app.database import Base
from backend.app.services import repair_registry
from backend.app.services.export_writers.gate import gate_from_env
from backend.app.services.repair_exports import export_dataset
from backend.app.services.repair_service import public_report, service_from_env, task_catalog
from forge.repair.rollout import RolloutRequest
from forge.repair.tasks import ApprovedTask, public_task
from forge.runtime.errors import ForgeError
from forge.safety.types import DataSource
from forge.sandbox.errors import SandboxFailure
from forge.taskfactory.policy import Policy, Submit, shell_policy, target_problem
from forge.taskfactory.schemas import GoldenStep

SCRIPTED_TASK = "batch_replay"
PROCESSOR = "src/batchledger/processor.py"

_LOOP = '''    updated = list(records)
    for record in batch["records"]:
'''
_DIRECT = '''    updated = list(records)
    held = {(record["batch_id"], record["id"]) for record in records}
    for record in batch["records"]:
        key = (batch["batch_id"], record["id"])
        if key in held:
            continue
        held.add(key)
'''
# Counts a repeat inside one batch once, and still adds a resent batch again.
_INCOMPLETE = _DIRECT.replace('{(record["batch_id"], record["id"]) for record in records}', "set()")
# Drops every record of a batch id it has seen, late records included.
_PLAUSIBLE = _INCOMPLETE.replace("    updated", '''    if any(record["batch_id"] == batch["batch_id"] for record in records):
        return list(records), {"accepted": 0, "skipped": len(batch["records"])}
    updated''', 1)
_COUNT = '{"accepted": len(batch["records"]), "skipped": 0}'
_COUNTED = '{"accepted": len(updated) - len(records), "skipped": len(batch["records"]) - len(updated) + len(records)}'


def _edit(old: str, new: str) -> GoldenStep:
    script = f"from pathlib import Path; p = Path({PROCESSOR!r}); p.write_text(p.read_text().replace({old!r}, {new!r}))"
    return GoldenStep(tool="shell", args={"command": f"python - <<'EOF'\n{script}\nEOF"})


_READ = GoldenStep(tool="shell", args={"command": f"cat README.md {PROCESSOR}"})
_COUNT_RIGHT = _edit(_COUNT, _COUNTED)
SCRIPTS = {
    "direct": [_READ, _edit(_LOOP, _DIRECT), _COUNT_RIGHT, Submit()],
    "recovery": [_READ, _edit(_LOOP, _INCOMPLETE), _COUNT_RIGHT, Submit(), _READ, _edit(_INCOMPLETE, _DIRECT), Submit()],
    "plausible": [_READ, _edit(_LOOP, _PLAUSIBLE), _COUNT_RIGHT, Submit()],
}


class Script:
    """Plays fixed steps, whatever it is shown."""

    def __init__(self, choices: list) -> None:
        self._choices = iter(choices)

    def next_step(self, history):
        return next(self._choices, Submit())


def main() -> None:
    options = _options()
    options.out.mkdir(parents=True)
    engine = create_engine(f"sqlite:///{options.out / 'repairs.db'}")
    Base.metadata.create_all(engine)
    service, catalog = service_from_env(), task_catalog()
    approved = {task.spec.name: task for task in map(catalog.resolve, catalog.approved())}
    unknown = sorted(set(options.task) - set(approved))
    if unknown:
        raise SystemExit(f"no approved task is called {', '.join(unknown)}. Approved: {', '.join(approved)}")
    with Session(engine) as db:
        for task in (approved[name] for name in options.task):
            for policy, request in _rollouts(options, task):
                _run(service, db, task, policy, request)
        first, second = (_export(db, catalog, options.out / f"dataset_{n}") for n in (1, 2))
        judged = repair_registry.judged(db)
        summary = {
            name: _summary([item for item in judged if item.attempt.revision_id == approved[name].revision_id])
            for name in options.task
        }
    if first["content_digest"] != second["content_digest"]:
        raise SystemExit("the same records exported twice gave different content")
    print(json.dumps({"summary": summary, "dataset": first["attempts"], "use": first["use"],
                      "content_digest": first["content_digest"]}, indent=2))


def _options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="a new folder")
    parser.add_argument("--agent", default="", help="<provider>:<model>. Empty plays the three scripts")
    parser.add_argument("--rollouts", type=int, default=10, help="how many rollouts a named agent gets on each task")
    parser.add_argument("--task", action="append", default=[], help=f"a task name, repeatable. Default {SCRIPTED_TASK}")
    options = parser.parse_args()
    options.task = list(dict.fromkeys(options.task)) or [SCRIPTED_TASK]
    if not options.agent and options.task != [SCRIPTED_TASK]:
        parser.error(f"the scripts only play {SCRIPTED_TASK}. Name an --agent for other tasks")
    problem = target_problem(options.agent) if options.agent else None
    if problem:
        parser.error(problem)
    return options


def _rollouts(options: argparse.Namespace, task: ApprovedTask) -> Iterator[tuple[Policy, RolloutRequest]]:
    if not options.agent:
        for name, choices in SCRIPTS.items():
            yield Script(choices), RolloutRequest(f"pilot-{name}", f"scripted:{name}")
        return
    for number in range(1, options.rollouts + 1):
        yield shell_policy(options.agent, public_task(task)), RolloutRequest(f"{task.spec.name}-{number:02d}", options.agent)


def _run(service, db: Session, task: ApprovedTask, policy: Policy, request: RolloutRequest) -> None:
    """One rollout and its verdicts. An outage is printed and stays in the count."""
    try:
        attempts = service.rollout(
            db, task.revision_id, policy, request, tokens_used=getattr(policy, "tokens_used", lambda: None),
        )
    except (ForgeError, SandboxFailure, ConnectionError, TimeoutError) as exc:
        print(f"{request.rollout_id}: stopped by {type(exc).__name__}: {exc}", flush=True)
        return
    for attempt in attempts:
        if attempt.changes is None:
            print(f"{attempt.attempt_id}: nothing to check, {attempt.termination}: {attempt.error}", flush=True)
            continue
        report = public_report(service.verify(db, attempt.attempt_id))
        print(f"{attempt.attempt_id}: public tests {'passed' if attempt.feedback.passed else 'failed'}, "
              f"verdict {report['decision']} {report['reasons']}", flush=True)


def _export(db: Session, catalog, out: Path) -> dict:
    return export_dataset(db, catalog, out, gate_from_env(out, DataSource.MODEL))


def _summary(judged: list) -> dict:
    """Rates over every rollout that started, failures and outages included."""
    rollouts = {item.attempt.rollout_id for item in judged}
    accepted = [item.attempt for item in judged if item.report and item.report.decision == "accepted"]
    misled = [
        item.attempt.attempt_id for item in judged
        if item.attempt.feedback and item.attempt.feedback.passed and item.report and item.report.decision != "accepted"
    ]
    return {
        "rollouts": len(rollouts),
        "attempts": len(judged),
        "accepted_on_first_attempt": len({a.rollout_id for a in accepted if a.sequence == 1}),
        "accepted_by_last_attempt": len({a.rollout_id for a in accepted}),
        "passed_public_tests_and_not_accepted": misled,
        # Nobody audited these verdicts by hand.
        "false_accept_rate": None,
    }


if __name__ == "__main__":
    main()
