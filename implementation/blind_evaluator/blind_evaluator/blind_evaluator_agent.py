"""Deterministic execution-metadata baseline for Blind Evaluator smoke tests.

This module deliberately does not call an API. It validates the sidecar data
flow and can be replaced later by an agent that receives the same sanitized
bundle contract.
"""

from __future__ import annotations

from typing import Any


def evaluate_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    ranking: list[dict[str, Any]] = []
    for candidate in bundle["candidates"]:
        score = 0.0
        evidence: list[str] = []
        if candidate["execution_status"] == "success":
            score += 60.0
            evidence.append("completed execution")
        else:
            evidence.append("execution did not complete")
        if candidate["code_status"] == "available":
            score += 20.0
            summary = candidate["code_summary"] or {}
            if summary.get("defines_solve_pde"):
                score += 10.0
                evidence.append("contains solve_pde entry point")
        else:
            evidence.append("final solver code unavailable")
        facts = candidate["execution_facts"]
        attempts = facts.get("num_attempts")
        restarts = facts.get("restarts_used")
        if isinstance(attempts, int):
            score -= min(10.0, float(max(attempts - 1, 0)))
        if isinstance(restarts, int):
            score -= min(5.0, float(restarts))
        ranking.append(
            {
                "candidate_id": candidate["blind_candidate_id"],
                "score": round(score, 6),
                "score_basis": "execution_metadata_baseline: execution completion, final-code availability, entry-point presence, and retry/restart burden only; no runtime signal is used",
                "confidence": 0.0,
                "validity": "accepted" if score >= 70.0 else "insufficient_evidence",
                "evidence": evidence,
                "warnings": ["No frozen numerical solution-array diagnostics are available."],
            }
        )
    ranking.sort(key=lambda item: (-item["score"], item["candidate_id"]))
    eligible = [item for item in ranking if item["validity"] == "accepted"]
    if not eligible:
        return {
            "selected_candidate_id": None,
            "ranking": ranking,
            "selection_confidence": 0.0,
            "abstain": True,
            "abstention_reason": "No candidate had both completed execution and leak-free final solver code.",
        }
    top = eligible[0]
    runner_up = eligible[1]["score"] if len(eligible) > 1 else 0.0
    confidence = min(0.95, 0.5 + max(0.0, top["score"] - runner_up) / 100.0)
    top["confidence"] = round(confidence, 6)
    return {
        "selected_candidate_id": top["candidate_id"],
        "ranking": ranking,
        "selection_confidence": round(confidence, 6),
        "abstain": False,
        "abstention_reason": None,
    }
