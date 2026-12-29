"""Queue jobs for repairs: verifying one attempt, and removing sandboxes a dead worker left."""
from __future__ import annotations

import logging

from backend.app.services.repair_service import service_from_env
from backend.app.worker.celery_app import celery
from forge.runtime.reliability.settings import get_reliability_settings
from forge.sandbox.selection import SandboxNotConfigured

logger = logging.getLogger(__name__)

RETRY_DELAY_S = 30
VERIFY_SOFT_LIMIT_S = 15 * 60
VERIFY_HARD_LIMIT_S = VERIFY_SOFT_LIMIT_S + 60
# The one quarantine reason that a later try may clear by itself.
_TRANSIENT = "sandbox_failed"


# Acknowledged after the work, so a worker that dies has its job delivered
# again. The service returns the stored verdict if there already is one.
@celery.task(
    bind=True, max_retries=None, acks_late=True, reject_on_worker_lost=True,
    soft_time_limit=VERIFY_SOFT_LIMIT_S, time_limit=VERIFY_HARD_LIMIT_S,
)
def verify_repair_attempt_task(self, attempt_id: str) -> str:
    """Verify a stored attempt and return the decision."""
    from backend.app.database import get_session_factory

    with get_session_factory()() as db:
        report = service_from_env().verify(db, attempt_id)
    if _TRANSIENT in report.reasons and self.request.retries < get_reliability_settings().retry_cap:
        raise self.retry(countdown=RETRY_DELAY_S)
    return report.decision


@celery.task
def reap_repair_sandboxes_task() -> list[str]:
    try:
        reaped = service_from_env().reap_expired()
    except SandboxNotConfigured:
        return []  # This deployment does not run repairs, so it has no sandboxes to remove.
    if reaped:
        logger.warning("Removed %d repair sandboxes whose lease ended", len(reaped))
    return reaped
