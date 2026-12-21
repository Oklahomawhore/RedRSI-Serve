"""Port of the existing 1022 PatchInbox schema validator."""

import uuid
from typing import Any, List, Optional, Tuple

from redrsi_serve.governance.contracts import FileEdit, PatchRequest

INBOX_SCHEMA_VERSION = 1


def validate_inbox_payload(payload: Any) -> Tuple[bool, str, Optional[PatchRequest]]:
    """Validate a versioned inbox submission and convert it to a ``PatchRequest``."""
    if not isinstance(payload, dict):
        return False, "Inbox payload must be a JSON object", None
    schema_v = int(payload.get("schema_version") or 1)
    if schema_v != INBOX_SCHEMA_VERSION:
        return (
            False,
            f"Unsupported schema_version={schema_v} (expected {INBOX_SCHEMA_VERSION})",
            None,
        )

    req_id = str(payload.get("req_id") or payload.get("trial_id") or "").strip()
    if not req_id:
        req_id = f"inbox-{uuid.uuid4().hex[:10]}"
    agent_id = str(payload.get("agent_id") or "").strip()
    role = str(payload.get("role") or (agent_id.replace("agent_", "") if agent_id else "")).strip()
    target_scope = str(payload.get("target_scope") or payload.get("scope") or "").strip()
    hypothesis = str(payload.get("hypothesis") or payload.get("description") or "").strip()
    if not agent_id:
        return False, "Missing required field: agent_id", None
    if not target_scope:
        return False, "Missing required field: target_scope", None
    if not hypothesis:
        return False, "Missing required field: hypothesis", None

    edits: List[FileEdit] = []
    raw_edits = payload.get("edits") or []
    if not isinstance(raw_edits, list):
        return False, "Field 'edits' must be a list", None
    for idx, item in enumerate(raw_edits):
        if not isinstance(item, dict) or not item.get("file_path"):
            return False, f"Invalid edit entry at index {idx}", None
        edits.append(
            FileEdit(
                file_path=str(item["file_path"]),
                symbol_name=str(item.get("symbol_name") or ""),
                search_code=str(item.get("search_code") or ""),
                replace_code=str(item.get("replace_code") or ""),
            )
        )

    files_to_modify = payload.get("files_to_modify") or {}
    if files_to_modify and not isinstance(files_to_modify, dict):
        return (
            False,
            "Field 'files_to_modify' must be a dict mapping relative path -> source",
            None,
        )
    for rel_p, full_src in (files_to_modify or {}).items():
        edits.append(
            FileEdit(
                file_path=str(rel_p),
                symbol_name="",
                search_code="",
                replace_code=str(full_src),
            )
        )

    launch_updates = dict(payload.get("launch_updates") or {})
    env_updates = {
        str(k): (None if v is None else str(v))
        for k, v in (payload.get("env_updates") or {}).items()
    }
    if not edits and not launch_updates and not env_updates and not payload.get("is_canary"):
        return (
            False,
            "Submission contains no edits, launch_updates, or env_updates (set is_canary=true for 0-op canary)",
            None,
        )

    declared_tier = str(payload.get("declared_eval_tier") or "").strip()
    if payload.get("force_cold_restart") and not declared_tier:
        declared_tier = "cold_restart"

    req = PatchRequest(
        req_id=req_id,
        agent_id=agent_id,
        role=role,
        target_scope=target_scope,
        hypothesis=hypothesis,
        edits=edits,
        launch_updates=launch_updates,
        env_updates=env_updates,
        unit_test_code=str(payload.get("unit_test_code") or ""),
        declared_eval_tier=declared_tier,
    )
    return True, "", req
