"""Human-in-the-Loop (HITL) review queue and 3-role RBAC permissions."""

from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from pdf_router.adaptive import AdaptiveTemplateRegistry

UserRole = Literal["ops_engineer", "business_reviewer", "manager"]

ROLE_PERMISSIONS: dict[str, set[str]] = {
    "ops_engineer": {
        "parse_pdf",
        "run_golden",
        "manage_cache",
        "view_reports",
        "view_error_analysis",
        "view_hitl_queue",
        "view_templates",
    },
    "business_reviewer": {
        "parse_pdf",
        "view_reports",
        "view_hitl_queue",
        "submit_hitl_review",
        "view_templates",
    },
    "manager": {
        "view_reports",
        "view_hitl_queue",
        "view_templates",
    },
}


def has_permission(role: str, permission: str) -> bool:
    """Return True if the given role holds the required permission."""
    return permission in ROLE_PERMISSIONS.get(role, set())


class ReviewTask(BaseModel):
    """Single document/page awaiting or completed by a business reviewer."""

    task_id: str
    doc_name: str
    page_num: int = Field(ge=1)
    tier: str
    routing_reason: str
    confidence: float = Field(ge=0.0, le=1.0)
    raw_text: str
    machine_fields: dict[str, str | None] = Field(default_factory=dict)
    reviewed_fields: dict[str, str | None] | None = None
    status: Literal["pending", "approved", "corrected"] = "pending"
    reviewer_role: str | None = None
    learned_template_id: str | None = None
    error_diff: list[dict[str, str]] = Field(default_factory=list)


class HITLReviewStore:
    """Thread-safe persistent HITL queue coordinating machine extraction & business reviewers."""

    def __init__(self, store_path: Path | None = None) -> None:
        self.store_path = Path(store_path) if store_path is not None else None
        self._lock = threading.RLock()
        self._tasks: dict[str, ReviewTask] = {}
        if self.store_path is not None and self.store_path.is_file():
            self._load()

    def _load(self) -> None:
        if self.store_path is None or not self.store_path.is_file():
            return
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            for item in raw.get("tasks", []):
                task = ReviewTask.model_validate(item)
                self._tasks[task.task_id] = task
        except Exception:
            self._tasks = {}

    def _save(self) -> None:
        if self.store_path is None:
            return
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"tasks": [t.model_dump(mode="json") for t in self._tasks.values()]}
        self.store_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def enqueue(
        self,
        *,
        doc_name: str,
        page_num: int,
        tier: str,
        routing_reason: str,
        confidence: float,
        raw_text: str,
        machine_fields: dict[str, str | None],
    ) -> ReviewTask:
        task = ReviewTask(
            task_id=f"rev_{uuid.uuid4().hex[:10]}",
            doc_name=doc_name,
            page_num=page_num,
            tier=tier,
            routing_reason=routing_reason,
            confidence=round(confidence, 4),
            raw_text=raw_text,
            machine_fields=machine_fields,
        )
        with self._lock:
            self._tasks[task.task_id] = task
            self._save()
        return task

    def list_tasks(self, status: str | None = None) -> list[ReviewTask]:
        with self._lock:
            items = list(self._tasks.values())
            if status:
                items = [t for t in items if t.status == status]
            return items

    def submit_review(
        self,
        *,
        task_id: str,
        reviewed_fields: dict[str, str | None],
        reviewer_role: str,
        adaptive_registry: AdaptiveTemplateRegistry | None = None,
        teach_template: bool = True,
    ) -> ReviewTask:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise KeyError(f"Review task not found: {task_id}")

            diffs: list[dict[str, str]] = []
            for key, human_val in reviewed_fields.items():
                mach_val = (task.machine_fields.get(key) or "").strip()
                hum_clean = (human_val or "").strip()
                if mach_val != hum_clean:
                    diffs.append(
                        {
                            "field": key,
                            "machine": mach_val or "<missing>",
                            "human": hum_clean or "<missing>",
                        }
                    )

            learned_id: str | None = None
            if teach_template and adaptive_registry is not None and diffs:
                tpl = adaptive_registry.learn_from_correction(
                    task.raw_text,
                    reviewed_fields,
                    template_name=f"Learned from {task.doc_name}",
                )
                if tpl is not None:
                    learned_id = tpl.template_id

            task.reviewed_fields = reviewed_fields
            task.status = "corrected" if diffs else "approved"
            task.reviewer_role = reviewer_role
            task.error_diff = diffs
            task.learned_template_id = learned_id
            self._save()
            return task

    def metrics(self, adaptive_registry: AdaptiveTemplateRegistry | None = None) -> dict[str, Any]:
        with self._lock:
            tasks = list(self._tasks.values())
            total = len(tasks)
            pending = sum(1 for t in tasks if t.status == "pending")
            approved = sum(1 for t in tasks if t.status == "approved")
            corrected = sum(1 for t in tasks if t.status == "corrected")
            return {
                "total_tasks": total,
                "pending": pending,
                "approved": approved,
                "corrected": corrected,
                "learned_templates": (
                    len(adaptive_registry.list_templates()) if adaptive_registry else 0
                ),
            }
