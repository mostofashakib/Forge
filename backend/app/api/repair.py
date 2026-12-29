"""Repairs over HTTP: list the tasks, submit changes, read the verdict."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.services import repair_registry, repair_service
from backend.app.services.repair_registry import ConflictingRecord
from backend.app.services.repair_service import TooManySubmissions, public_report, submit, task_catalog
from backend.app.worker.repair_tasks import verify_repair_attempt_task
from forge.contracts.repair import ExternalSubmission
from forge.repair.tasks import ApprovalMismatch, UnknownRevision
from forge.sandbox.selection import SandboxNotConfigured, chosen_provider
from forge.settings import repair_submissions_per_hour

router = APIRouter(prefix="/api/repair")


@router.get("/tasks")
def list_tasks() -> list[dict]:
    try:
        return repair_service.public_tasks(task_catalog())
    except ApprovalMismatch as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/submissions", status_code=202)
def submit_repair(submission: ExternalSubmission, db: Session = Depends(get_db)) -> dict:
    """Queue the changes for verification. Sending the same request again is safe."""
    try:
        chosen_provider()
        attempt_id = submit(db, task_catalog(), submission, hourly_limit=repair_submissions_per_hour())
    except SandboxNotConfigured as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except TooManySubmissions as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except UnknownRevision as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ApprovalMismatch, ConflictingRecord) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    try:
        verify_repair_attempt_task.delay(attempt_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="the job queue is not reachable, send the request again") from exc
    return {"attempt_id": attempt_id}


@router.get("/attempts/{attempt_id}/report")
def get_report(attempt_id: str, db: Session = Depends(get_db)) -> dict:
    if repair_registry.get_attempt(db, attempt_id) is None:
        raise HTTPException(status_code=404, detail="attempt not found")
    report = repair_registry.authoritative_report(db, attempt_id)
    return public_report(report) if report else {"attempt_id": attempt_id, "decision": None}
