"""A dataset folder built from stored repair attempts and their authoritative reports.

Every row passes the safety gate. Files are written first and the manifest
last, so a folder without a manifest is an export that did not finish.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from sqlalchemy.orm import Session

from backend.app.services import repair_registry
from backend.app.services.export_writers.files import stored_rollout, write_jsonl, write_rollouts
from backend.app.services.export_writers.gate import DatasetGate
from backend.app.services.export_writers.manifest import MANIFEST_FILE, dataset_manifest
from forge.contracts.repair import ResourceUse
from forge.repair.dataset import GRPO_FILE, PROVENANCE_FILE, Admission, Curation, admit, dataset_rows
from forge.repair.tasks import TaskCatalog
from forge.runtime.canonical import canonical_hash

_LABELS = ("direct", "recovery", "negative", "excluded")


def export_dataset(
    db: Session, catalog: TaskCatalog, out_dir: Path, gate: DatasetGate, *, allow_simulated: bool = False
) -> dict:
    """Write the folder and return its manifest. Raises FileExistsError rather than add to an earlier export."""
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} already exists. Export to a new folder.")
    revisions = {revision_id: catalog.resolve(revision_id) for revision_id in catalog.approved()}
    curation = Curation(
        revisions={name: (task.plan.split, task.revision_digest) for name, task in revisions.items()},
        allow_simulated=allow_simulated,
    )
    admissions = admit(repair_registry.judged(db), curation)
    files = _screened(dataset_rows(admissions), gate)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in files.items():
        if name == GRPO_FILE:
            write_rollouts(out_dir / name, [stored_rollout(row) for row in rows])
        else:
            write_jsonl(out_dir / name, rows)
    digests = {name: canonical_hash(rows) for name, rows in files.items()}
    manifest = dataset_manifest(
        files=sorted(files),
        safety=gate.stats(),
        source="repair_attempts",
        rows={name: len(rows) for name, rows in files.items()},
        content_digests=digests,
        content_digest=canonical_hash(digests),
        task_revisions=sorted({a.judged.attempt.revision_id for a in admissions if a.label != "excluded"}),
        allow_simulated=allow_simulated,
        attempts=_attempt_counts(admissions),
        use=_use(db, admissions),
    )
    _publish(out_dir / MANIFEST_FILE, manifest)
    return manifest


def _screened(files: dict[str, list[dict]], gate: DatasetGate) -> dict[str, list[dict]]:
    """The rows the gate admits. Provenance is Forge's own ids and digests, so it skips the gate and lists where each attempt went."""
    kept = {name: list(gate.admitted(rows, f"repair {name}")) for name, rows in files.items() if name != PROVENANCE_FILE}
    found_in: dict[str, list[str]] = {}
    for name in sorted(kept):
        for episode_id in {row["episode_id"] for row in kept[name]}:
            found_in.setdefault(episode_id, []).append(name)
    kept[PROVENANCE_FILE] = [{**row, "files": found_in.get(row["attempt_id"], [])} for row in files[PROVENANCE_FILE]]
    return kept


def _attempt_counts(admissions: Sequence[Admission]) -> dict:
    labels = Counter[str](admission.label for admission in admissions)
    reasons = Counter(admission.reason for admission in admissions if admission.reason)
    return {
        "total": len(admissions),
        **{label: labels[label] for label in _LABELS},
        "excluded_by_reason": dict(sorted(reasons.items())),
    }


def _use(db: Session, admissions: Sequence[Admission]) -> dict:
    """What all the work took, rejected and failed work included. One unknown cost makes the total unknown."""
    uses: list[ResourceUse] = [a.judged.attempt.use for a in admissions if a.judged.attempt.use]
    uses += [report.use for report in repair_registry.all_reports(db)]
    accepted = sum(admission.label in ("direct", "recovery") for admission in admissions)
    known = [use.cost_usd for use in uses if use.cost_usd is not None]
    unknown = len(uses) - len(known)
    cost = None if unknown else math.fsum(known)
    counted = [a.judged.attempt.use.tokens if a.judged.attempt.use else None for a in admissions]
    tokens = None if None in counted else sum(count or 0 for count in counted)
    duration = sum(use.duration_s for use in uses)
    return {
        "duration_s": duration,
        "duration_s_per_accepted": duration / accepted if accepted else None,
        "tokens": tokens,
        "tokens_per_accepted": tokens / accepted if accepted and tokens is not None else None,
        "cost_usd": cost,
        "cost_per_accepted_usd": cost / accepted if accepted and cost is not None else None,
        "records_with_unknown_cost": unknown,
    }


def _publish(path: Path, manifest: dict) -> None:
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(manifest, indent=2))
    partial.replace(path)
