"""Schema constants and validation for the isolated Blind Evaluator."""

from __future__ import annotations

from typing import Any

BLIND_EVALUATOR_VERSION = "0.2.0-sidecar"


def validate_blind_selection(payload: dict[str, Any]) -> None:
    """Validate the public, authoritative selection record.

    The record intentionally contains aliases only; original candidate IDs remain
    in the private alias map and are unavailable to the evaluator.
    """

    required = {
        "problem_id",
        "experiment_label",
        "candidate_pool_scope",
        "blind_evaluator_version",
        "selected_candidate_id",
        "ranking",
        "abstain",
        "abstention_reason",
        "input_manifest_hash",
        "mode",
        "evaluator_mode_version",
        "prompt_sha256",
        "seed",
        "locked",
    }
    missing = required.difference(payload)
    if missing:
        raise ValueError(f"Blind selection missing required fields: {sorted(missing)}")
    if not isinstance(payload["ranking"], list):
        raise ValueError("Blind selection ranking must be a list")
    mode = payload["mode"]
    if mode == "execution_metadata_baseline":
        if "selection_confidence" not in payload:
            raise ValueError("Baseline blind selection must contain selection_confidence")
        for item in payload["ranking"]:
            if "score_basis" not in item:
                raise ValueError("Baseline ranking items must state their score basis")
    elif mode == "agent_blind_evaluator":
        agent_required = {"equivalent_preferred_set", "selection_basis", "global_warnings"}
        missing_agent_fields = agent_required.difference(payload)
        if missing_agent_fields:
            raise ValueError(f"Agent blind selection missing fields: {sorted(missing_agent_fields)}")
    else:
        raise ValueError(f"Unsupported blind evaluator mode: {mode}")
    if payload["abstain"]:
        if payload["selected_candidate_id"] is not None:
            raise ValueError("Abstained selections must not name a candidate")
    elif payload["selected_candidate_id"] is None:
        raise ValueError("Non-abstained selections must name an alias")
    aliases = [item.get("candidate_id") for item in payload["ranking"]]
    if len(aliases) != len(set(aliases)):
        raise ValueError("Blind selection ranking contains duplicate aliases")
    prohibited = {"best_plan_id", "l2_error", "exact_error", "oracle_rank", "reference_error"}
    if prohibited.intersection(payload):
        raise ValueError("Blind selection contains prohibited oracle fields")
