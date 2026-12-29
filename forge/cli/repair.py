"""`forge repair`: approve a task, attempt it, verify changes, and export the results."""
from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import typer

from forge.contracts.repair import ExternalSubmission, VerificationReport

app = typer.Typer(help="Attempt and verify software repairs.", no_args_is_help=True)

_NOT_ACCEPTED = 1
_COULD_NOT_RUN = 2


@app.command()
def tasks() -> None:
    """List the approved tasks as an agent sees them."""
    from backend.app.services.repair_service import public_tasks, task_catalog

    with _explained():
        typer.echo(json.dumps(public_tasks(task_catalog()), indent=2))


@app.command()
def approve(name: str = typer.Argument(..., help="Task folder name")) -> None:
    """Check that a task's plan tells right from wrong, then lock it as a revision."""
    from backend.app.services.repair_service import service_from_env

    with _explained():
        typer.echo(service_from_env().approve(name))


@app.command()
def rollout(
    revision: str = typer.Option(..., "--revision", help="Approved revision id"),
    agent: str = typer.Option(..., "--agent", help="<provider>:<model>, such as ollama:qwen3.8:27b"),
    rollout_id: str = typer.Option("", "--rollout-id", help="A new id. One is made up when this is empty"),
) -> None:
    """Let a model attempt a task, then verify every attempt."""
    from backend.app.services.repair_service import service_from_env, task_catalog
    from forge.repair.rollout import RolloutRequest
    from forge.repair.tasks import public_task
    from forge.taskfactory.policy import shell_policy, target_problem

    with _explained(), _session() as db:
        problem = target_problem(agent)
        if problem:
            raise ValueError(problem)
        policy = shell_policy(agent, public_task(task_catalog().resolve(revision)))
        service = service_from_env()
        request = RolloutRequest(rollout_id or f"roll-{uuid.uuid4().hex[:12]}", agent)
        attempts = service.rollout(db, revision, policy, request, tokens_used=policy.tokens_used)
        reports = [service.verify(db, attempt.attempt_id) for attempt in attempts if attempt.changes is not None]
    if not reports:
        typer.echo(f"Error: the attempt left nothing to check: {attempts[-1].error}", err=True)
        raise typer.Exit(_COULD_NOT_RUN)
    _finish(reports)


@app.command()
def verify(
    revision: str = typer.Option(..., "--revision", help="Approved revision id"),
    workspace: Path = typer.Option(..., "--workspace", exists=True, file_okay=False, help="Folder with the finished work"),
    request_id: str = typer.Option("", "--request-id", help="Your id for this submission. One is made up when this is empty"),
    author: str = typer.Option("external:unknown", "--author", help="Who or what wrote the changes"),
) -> None:
    """Verify a folder someone else worked in. No agent runs."""
    from backend.app.services.repair_service import service_from_env, submit, task_catalog
    from forge.repair.trees import change_set, read_directory

    with _explained(), _session() as db:
        service, catalog = service_from_env(), task_catalog()
        changes = change_set(catalog.resolve(revision).baseline, read_directory(workspace))
        submission = ExternalSubmission(
            revision_id=revision, request_id=request_id or uuid.uuid4().hex[:12], behavior_model=author,
            changes=changes.changes,
        )
        report = service.verify(db, submit(db, catalog, submission))
    _finish([report])


@app.command()
def reverify(attempt_id: str = typer.Argument(..., help="A stored attempt")) -> None:
    """Get the verdict on a stored attempt, running its checks again if none was reached. No agent runs."""
    from backend.app.services.repair_service import service_from_env

    with _explained(), _session() as db:
        report = service_from_env().verify(db, attempt_id)
    _finish([report])


@app.command()
def export(
    out: Path = typer.Option(..., "--out", help="New folder for the dataset"),
    allow_simulated: bool = typer.Option(False, help="Include attempts that ran without real isolation"),
) -> None:
    """Write the training dataset from stored reports."""
    from backend.app.services.export_writers.gate import gate_from_env
    from backend.app.services.repair_exports import export_dataset
    from backend.app.services.repair_service import task_catalog
    from forge.safety.types import DataSource

    with _explained(), _session() as db:
        gate = gate_from_env(out, DataSource.MODEL)
        manifest = export_dataset(db, task_catalog(), out, gate, allow_simulated=allow_simulated)
    typer.echo(json.dumps(manifest["attempts"], indent=2))


def _finish(reports: list[VerificationReport]) -> None:
    """Print each verdict. The exit code follows the last one."""
    from backend.app.services.repair_service import public_report

    for report in reports:
        typer.echo(json.dumps(public_report(report), indent=2))
    if reports[-1].decision != "accepted":
        raise typer.Exit(_NOT_ACCEPTED if reports[-1].decision != "quarantined" else _COULD_NOT_RUN)


@contextmanager
def _session() -> Iterator:
    from backend.app.database import get_session_factory, init_db

    init_db()
    with get_session_factory()() as db:
        yield db


@contextmanager
def _explained() -> Iterator[None]:
    """Turn a refusal or an outage into one line and its own exit code."""
    from forge.repair.tasks import ApprovalMismatch
    from forge.runtime.reliability.failures import InfrastructureCrash

    try:
        yield
    except (ValueError, LookupError, OSError, RuntimeError, ApprovalMismatch, InfrastructureCrash) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(_COULD_NOT_RUN) from exc
