"""API-backed, oracle-free candidate-comparison evaluator.

The module consumes only the sanitized bundle built by the sidecar loader. It
does not import, locate, or read the frozen evaluator, exact-error tables, or
analytical solutions.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
import hashlib
from pathlib import Path
from typing import Any, Callable

from .sanitize_inputs import assert_no_oracle_leakage

AGENT_EVALUATOR_VERSION = "agent_blind_evaluator_v3"
PROMPT_PATH = Path(__file__).with_name("prompts") / "agent_blind_evaluator_v2.txt"
RANK_CONTRACT_PATH = Path(__file__).with_name("prompts") / "agent_blind_evaluator_v3_rank_contract.txt"


def load_system_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8") + RANK_CONTRACT_PATH.read_text(encoding="utf-8")


def prompt_sha256() -> str:
    return hashlib.sha256(load_system_prompt().encode("utf-8")).hexdigest()


def _public_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    """Create the exact payload exposed to the external evaluator."""

    payload = {
        "problem_id": bundle["problem_id"],
        "problem_specification": bundle["problem_specification"],
        "candidates": bundle["candidates"],
        "required_response": {
            "selected_candidate_id": "candidate alias or null",
            "abstain": "boolean",
            "abstention_reason": "string or null",
            "equivalent_preferred_set": ["candidate aliases with equivalent preferred evidence"],
            "ranking": [
                {
                    "candidate_id": "candidate alias",
                    "validity": "accepted|rejected|insufficient_evidence",
                    "evidence_strength": "strong|moderate|weak|none",
                    "scores": {
                        "numerical_verification": "number from 0 to 50",
                        "method_pde_compatibility": "number from 0 to 25",
                        "implementation_fidelity": "number from 0 to 20",
                        "computational_efficiency": "number from 0 to 5",
                        "total": "sum of the four component scores, 0 to 100",
                    },
                    "relative_rank": "positive integer; 1 is strongest",
                    "resolution_evidence": "verified_refinement|verified_stability_or_consistency|not_used_as_accuracy_evidence",
                    "evidence_used": ["plan|code_summary|execution_metadata|execution_log_summary|solver_replay_timing|resource_information|numerical_diagnostics"],
                    "score_evidence": {
                        "numerical_verification": ["concise evidence statement"],
                        "method_pde_compatibility": ["concise evidence statement"],
                        "implementation_fidelity": ["concise evidence statement"],
                        "computational_efficiency": ["concise evidence statement"],
                    },
                    "strengths": ["short evidence-based statements"],
                    "weaknesses": ["short evidence-based statements"],
                    "warnings": ["short evidence-based statements"],
                }
            ],
            "selection_basis": ["short evidence-based statements"],
            "global_warnings": ["string"],
        },
    }
    assert_no_oracle_leakage(payload, label="agent-visible blind bundle")
    return payload


def _parse_json_response(content: str) -> dict[str, Any]:
    content = content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1]
        content = content.rsplit("```", 1)[0]
    payload = json.loads(content)
    if not isinstance(payload, dict):
        raise ValueError("Agent response must be a JSON object")
    return payload


def _validate_agent_result(result: dict[str, Any], aliases: set[str]) -> dict[str, Any]:
    required = {
        "selected_candidate_id",
        "abstain",
        "abstention_reason",
        "equivalent_preferred_set",
        "ranking",
        "selection_basis",
        "global_warnings",
    }
    missing = required.difference(result)
    if missing:
        raise ValueError(f"Agent response missing fields: {sorted(missing)}")
    if not isinstance(result["ranking"], list) or len(result["ranking"]) != len(aliases):
        raise ValueError("Agent response must rank every candidate exactly once")
    if not isinstance(result["abstain"], bool):
        raise ValueError("Agent abstain field must be boolean")
    if result["abstention_reason"] is not None and not isinstance(result["abstention_reason"], str):
        raise ValueError("Agent abstention_reason must be a string or null")
    if not isinstance(result["equivalent_preferred_set"], list):
        raise ValueError("Agent equivalent_preferred_set must be a list")
    if not isinstance(result["selection_basis"], list) or not isinstance(result["global_warnings"], list):
        raise ValueError("Agent selection_basis and global_warnings must be lists")

    component_limits = {
        "numerical_verification": 50,
        "method_pde_compatibility": 25,
        "implementation_fidelity": 20,
        "computational_efficiency": 5,
    }
    required_item = {
        "candidate_id",
        "validity",
        "evidence_strength",
        "scores",
        "relative_rank",
        "resolution_evidence",
        "evidence_used",
        "score_evidence",
        "strengths",
        "weaknesses",
        "warnings",
    }
    seen: set[str] = set()
    ranks: list[int] = []
    accepted: set[str] = set()
    evidence_sources = {
        "plan",
        "code_summary",
        "execution_metadata",
        "execution_log_summary",
        "solver_replay_timing",
        "resource_information",
        "numerical_diagnostics",
    }
    for item in result["ranking"]:
        if not isinstance(item, dict):
            raise ValueError("Each ranking entry must be an object")
        missing_item = required_item.difference(item)
        if missing_item:
            raise ValueError(f"Agent ranking entry missing fields: {sorted(missing_item)}")
        alias = item.get("candidate_id")
        if alias not in aliases or alias in seen:
            raise ValueError("Agent response contains invalid or duplicate candidate alias")
        seen.add(alias)
        if item["validity"] not in {"accepted", "rejected", "insufficient_evidence"}:
            raise ValueError("Agent candidate validity is invalid")
        if item["evidence_strength"] not in {"strong", "moderate", "weak", "none"}:
            raise ValueError("Agent candidate evidence_strength is invalid")
        if not isinstance(item["relative_rank"], int) or item["relative_rank"] < 1:
            raise ValueError("Agent relative_rank must be a positive integer")
        ranks.append(item["relative_rank"])
        if item["resolution_evidence"] not in {
            "verified_refinement",
            "verified_stability_or_consistency",
            "not_used_as_accuracy_evidence",
        }:
            raise ValueError("Agent resolution_evidence is invalid")
        evidence_used = item["evidence_used"]
        if (
            not isinstance(evidence_used, list)
            or not evidence_used
            or len(evidence_used) != len(set(evidence_used))
            or any(source not in evidence_sources for source in evidence_used)
        ):
            raise ValueError("Agent evidence_used must be a non-empty unique list of supported evidence sources")
        if item["validity"] == "accepted" and not any(source != "plan" for source in evidence_used):
            raise ValueError("Accepted candidates must use non-plan evidence; plan-only ranking is prohibited")
        score_evidence = item["score_evidence"]
        if not isinstance(score_evidence, dict) or set(score_evidence) != set(component_limits):
            raise ValueError("Agent score_evidence must contain exactly the four scoring components")
        if not all(
            isinstance(entries, list)
            and entries
            and all(isinstance(entry, str) and entry.strip() for entry in entries)
            for entries in score_evidence.values()
        ):
            raise ValueError("Agent score_evidence entries must be non-empty lists of concise statements")
        if not all(isinstance(item[field], list) for field in ("strengths", "weaknesses", "warnings")):
            raise ValueError("Agent strengths, weaknesses, and warnings must be lists")
        scores = item["scores"]
        if not isinstance(scores, dict) or set(scores) != {*component_limits, "total"}:
            raise ValueError("Agent scores must contain exactly the five required score fields")
        for field, limit in component_limits.items():
            value = scores[field]
            if not isinstance(value, (int, float)) or not 0 <= value <= limit:
                raise ValueError(f"Agent score {field} must be in [0, {limit}]")
        total = scores["total"]
        expected_total = sum(float(scores[field]) for field in component_limits)
        if not isinstance(total, (int, float)) or not 0 <= total <= 100 or abs(float(total) - expected_total) > 1e-6:
            raise ValueError("Agent total score must equal the four component scores")
        if item["validity"] == "accepted":
            accepted.add(alias)

    distinct_ranks = sorted(set(ranks))
    if not distinct_ranks or distinct_ranks[0] != 1 or distinct_ranks != list(range(1, distinct_ranks[-1] + 1)):
        raise ValueError("Agent relative_rank values must start at 1 and have no gaps; ties are allowed")
    preferred = result["equivalent_preferred_set"]
    if len(preferred) != len(set(preferred)) or any(alias not in accepted for alias in preferred):
        raise ValueError("Agent equivalent_preferred_set must contain unique accepted candidate aliases")
    if result["abstain"]:
        if result["selected_candidate_id"] is not None:
            raise ValueError("Abstained agent response must not name a candidate")
        if preferred:
            raise ValueError("Abstained agent response must not name an equivalent preferred set")
        if any(item["validity"] != "rejected" for item in result["ranking"]):
            raise ValueError("Agent may abstain only when every candidate has a hard validity failure")
    else:
        selected = result["selected_candidate_id"]
        if selected not in accepted:
            raise ValueError("Agent must select an accepted candidate alias")
        if selected not in preferred:
            raise ValueError("Agent selection must belong to equivalent_preferred_set")
        if not preferred:
            raise ValueError("Non-abstained agent response needs an equivalent preferred set")
    # The response must itself avoid accidentally reintroducing forbidden data.
    assert_no_oracle_leakage(result, label="agent blind-evaluator response")
    return result


def _openai_request(*, system_prompt: str, user_payload: dict[str, Any], model: str, temperature: float) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required only for agent_blind_evaluator mode.")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    payload = {
        "model": model,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, sort_keys=True)},
        ],
    }
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise RuntimeError(f"Blind Evaluator API call failed ({exc.code}): {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Blind Evaluator API request could not reach {base_url}: {exc}") from exc
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected Blind Evaluator API response: {json.dumps(data)[:1000]}") from exc


def evaluate_bundle(
    bundle: dict[str, Any],
    *,
    model: str,
    temperature: float = 0.0,
    requester: Callable[..., str] | None = None,
) -> dict[str, Any]:
    """Evaluate a sanitized bundle with an external agent, lazily calling the API."""

    payload = _public_bundle(bundle)
    requester = requester or _openai_request
    content = requester(system_prompt=load_system_prompt(), user_payload=payload, model=model, temperature=temperature)
    result = _parse_json_response(content)
    return _validate_agent_result(result, {item["blind_candidate_id"] for item in bundle["candidates"]})
