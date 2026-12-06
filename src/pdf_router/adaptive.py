"""Adaptive Template Registry that learns new document layouts from human reviewer feedback."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from pathlib import Path

from pydantic import BaseModel, Field


class LearnedTemplate(BaseModel):
    """Extraction template automatically learned from business reviewer corrections."""

    template_id: str
    name: str
    anchor_keywords: list[str] = Field(default_factory=list)
    field_patterns: dict[str, str] = Field(default_factory=dict)
    learned_from_corrections: int = Field(default=1, ge=1)
    times_applied: int = Field(default=0, ge=0)


class AdaptiveTemplateRegistry:
    """Persistent registry of layout/label templates learned from HITL corrections.

    When a business reviewer corrects fields on a previously unseen document template,
    the registry extracts the label-to-value anchor pattern so subsequent documents
    sharing that template are extracted automatically without manual intervention.
    """

    def __init__(self, store_path: Path | None = None) -> None:
        self.store_path = Path(store_path) if store_path is not None else None
        self._lock = threading.RLock()
        self._templates: dict[str, LearnedTemplate] = {}
        if self.store_path is not None and self.store_path.is_file():
            self._load()

    def _load(self) -> None:
        if self.store_path is None or not self.store_path.is_file():
            return
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            for item in raw.get("templates", []):
                tpl = LearnedTemplate.model_validate(item)
                self._templates[tpl.template_id] = tpl
        except Exception:
            self._templates = {}

    def _save(self) -> None:
        if self.store_path is None:
            return
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"templates": [t.model_dump(mode="json") for t in self._templates.values()]}
        self.store_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def list_templates(self) -> list[LearnedTemplate]:
        with self._lock:
            return list(self._templates.values())

    def learn_from_correction(
        self,
        raw_text: str,
        corrected_fields: dict[str, str | None],
        template_name: str | None = None,
    ) -> LearnedTemplate | None:
        """Infer label-anchor regexes from (raw_text, corrected_fields) and register template."""
        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        if not lines:
            return None

        field_patterns: dict[str, str] = {}
        anchors: list[str] = []

        # Use first non-empty title/header line as a primary layout anchor
        if lines:
            header_anchor = re.sub(r"\d+", "", lines[0]).strip()
            if len(header_anchor) >= 6:
                anchors.append(header_anchor[:60])

        for field_name, val in corrected_fields.items():
            if not val or not str(val).strip():
                continue
            val_str = str(val).strip()
            for ln in lines:
                idx = ln.find(val_str)
                if idx <= 0:
                    continue
                prefix = ln[:idx].strip()
                # Extract clean label prefix ending with ':' or '-'
                label_clean = prefix.rstrip(":- ").strip()
                if len(label_clean) >= 2:
                    escaped_label = re.escape(label_clean)
                    pattern = rf"(?im){escaped_label}\s*[:\-]\s*([^\n]+)"
                    field_patterns[field_name] = pattern
                    if label_clean not in anchors and len(anchors) < 5:
                        anchors.append(label_clean)
                    break

        if not field_patterns:
            return None

        fingerprint_src = "|".join(sorted(anchors)) or "|".join(sorted(field_patterns.keys()))
        tpl_id = f"tpl_{hashlib.sha256(fingerprint_src.encode('utf-8')).hexdigest()[:10]}"

        with self._lock:
            existing = self._templates.get(tpl_id)
            if existing is not None:
                merged_patterns = {**existing.field_patterns, **field_patterns}
                merged_anchors = list(dict.fromkeys([*existing.anchor_keywords, *anchors]))[:6]
                tpl = existing.model_copy(
                    update={
                        "anchor_keywords": merged_anchors,
                        "field_patterns": merged_patterns,
                        "learned_from_corrections": existing.learned_from_corrections + 1,
                    }
                )
            else:
                tpl = LearnedTemplate(
                    template_id=tpl_id,
                    name=template_name or (anchors[0] if anchors else tpl_id),
                    anchor_keywords=anchors,
                    field_patterns=field_patterns,
                    learned_from_corrections=1,
                    times_applied=0,
                )
            self._templates[tpl_id] = tpl
            self._save()
            return tpl

    def match_and_extract(self, raw_text: str) -> tuple[str | None, dict[str, str]]:
        """Match a learned template against raw_text and extract fields using learned patterns."""
        if not raw_text:
            return None, {}

        with self._lock:
            best_tpl: LearnedTemplate | None = None
            best_score = 0
            text_lower = raw_text.lower()

            for tpl in self._templates.values():
                hits = sum(1 for kw in tpl.anchor_keywords if kw.lower() in text_lower)
                if hits > best_score and hits >= max(1, len(tpl.anchor_keywords) // 2):
                    best_score = hits
                    best_tpl = tpl

            if best_tpl is None:
                return None, {}

            extracted: dict[str, str] = {}
            for field_name, pattern in best_tpl.field_patterns.items():
                m = re.search(pattern, raw_text)
                if m:
                    val = m.group(1).strip()
                    if val:
                        extracted[field_name] = val

            if extracted:
                best_tpl.times_applied += 1
                self._save()
                return best_tpl.template_id, extracted

            return None, {}
