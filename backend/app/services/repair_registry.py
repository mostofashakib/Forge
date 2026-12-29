"""Repair attempts and verification reports as stored. Nothing here is updated or deleted."""
from __future__ import annotations

import json
from datetime import datetime

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.models import RepairAttempt, RepairReport
from forge.contracts.repair import AttemptRecord, VerificationReport
from forge.repair.dataset import Judged
from forge.repair.verifier import Verification


EXTERNAL_PREFIX = "ext-"


class ConflictingRecord(RuntimeError):
    """An id is already taken by different content."""


def add_attempt(db: Session, record: AttemptRecord) -> None:
    """Store the attempt. Storing the same one again changes nothing."""
    db.add(RepairAttempt(
        id=record.attempt_id, rollout_id=record.rollout_id, sequence=record.sequence,
        revision_id=record.revision_id, record_json=record.model_dump_json(),
    ))
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        if get_attempt(db, record.attempt_id) != record:
            raise ConflictingRecord(f"attempt {record.attempt_id} already exists with other content") from None


def get_attempt(db: Session, attempt_id: str) -> AttemptRecord | None:
    row = db.get(RepairAttempt, attempt_id)
    return AttemptRecord.model_validate_json(row.record_json) if row else None


def rollout_exists(db: Session, rollout_id: str) -> bool:
    return db.query(RepairAttempt).filter(RepairAttempt.rollout_id == rollout_id).first() is not None


def external_since(db: Session, task_name: str, since: datetime) -> int:
    """How many outside submissions a task has had, over all of its revisions."""
    return db.query(RepairAttempt).filter(
        RepairAttempt.rollout_id.startswith(EXTERNAL_PREFIX, autoescape=True),
        RepairAttempt.revision_id.startswith(f"{task_name}@", autoescape=True),
        RepairAttempt.created_at >= since,
    ).count()


def add_report(db: Session, verification: Verification) -> VerificationReport:
    """Store the report and its evidence together. Returns the one already stored if another worker was first."""
    report = verification.report
    db.add(RepairReport(
        report_id=report.report_id, attempt_id=report.attempt_id, operation_key=report.operation_key,
        try_number=report.try_number, decision=report.decision, report_json=report.model_dump_json(),
        evidence_json=json.dumps(verification.evidence),
    ))
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        return _report(db.query(RepairReport).filter(RepairReport.report_id == report.report_id).one())
    return report


def reports(db: Session, attempt_id: str) -> list[VerificationReport]:
    """Every report on the attempt, oldest first."""
    return [_report(row) for row in _rows(db).filter(RepairReport.attempt_id == attempt_id)]


def authoritative_report(db: Session, attempt_id: str) -> VerificationReport | None:
    return _authoritative(reports(db, attempt_id))


def judged(db: Session) -> list[Judged]:
    """Every attempt with its authoritative report, in the order they were stored."""
    by_attempt = _reports_by_attempt(db)
    rows = db.query(RepairAttempt).order_by(RepairAttempt.created_at, RepairAttempt.id)
    return [
        Judged(AttemptRecord.model_validate_json(row.record_json), _authoritative(by_attempt.get(row.id, [])))
        for row in rows
    ]


def all_reports(db: Session) -> list[VerificationReport]:
    return [_report(row) for row in _rows(db)]


def _authoritative(found: list[VerificationReport]) -> VerificationReport | None:
    """The newest report that reached a verdict. A later outage does not undo one."""
    settled = [report for report in found if report.decision != "quarantined"]
    ranked = settled or found
    return ranked[-1] if ranked else None


def _reports_by_attempt(db: Session) -> dict[str, list[VerificationReport]]:
    grouped: dict[str, list[VerificationReport]] = {}
    for report in all_reports(db):
        grouped.setdefault(report.attempt_id, []).append(report)
    return grouped


def _rows(db: Session):
    return db.query(RepairReport).order_by(RepairReport.id)


def _report(row: RepairReport) -> VerificationReport:
    return VerificationReport.model_validate_json(row.report_json)
