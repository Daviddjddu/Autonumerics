"""Exercise both arms, the solver worker, selection, and accounting without an API key."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import revision_runner as runner


PROBLEM = "laplace_2d_dirichlet_harmonic"
SOLVER = '''import numpy as np
def solve_pde(pde_spec, plan):
    x = np.linspace(0, 1, 33)
    y = np.linspace(0, 1, 33)
    u = np.zeros((33, 33))
    u[:, -1] = np.sin(np.pi*x)
    for step in range(8000):
        u[1:-1, 1:-1] = (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:])/4
    return {"u": u, "coords": {"x": x, "y": y}}
'''


def mock_provider(payload):
    stage = runner.active_budget.get().stage
    if stage == "single_agent":
        answer = {"action": "submit", "code": SOLVER, "plan": {}}
    elif stage == "one_shot":
        answer = {"code": SOLVER, "plan": {"method": "jacobi finite difference"}}
    elif stage == "formulator":
        answer = {"equation_type": "laplace", "governing_equation": "u_xx + u_yy = 0",
                  "domain": {"bounds": {"x": [0, 1], "y": [0, 1]}}, "spatial_variables": ["x", "y"],
                  "spatial_dimension": 2, "time_dependent": False, "boundary_conditions": {"type": "Dirichlet"}}
    elif stage == "planner":
        plan = {"plan_id": "fd", "description": "finite difference", "spatial_discretization": {
            "scheme": "finite_difference", "Nx": 33, "Ny": 33, "order": 2}}
        answer = [plan, {**plan, "plan_id": "fd_duplicate"}]
    elif stage == "plan_scorer":
        answer = [{"plan_id": "plan_01", "score": 10, "rationale": "finite difference"}]
    elif stage == "coder":
        answer = SOLVER
    elif stage == "blind_selection":
        components = {"numerical_verification": 10, "method_pde_compatibility": 15,
                      "implementation_fidelity": 10, "computational_efficiency": 3}
        ids = [item["blind_candidate_id"] for item in json.loads(payload["messages"][1]["content"])["candidates"]]
        chosen = ids[0]
        answer = {"selected_candidate_id": chosen, "abstain": False, "abstention_reason": None,
                  "equivalent_preferred_set": [chosen], "selection_basis": ["execution"],
                  "global_warnings": [], "ranking": [{"candidate_id": cid, "relative_rank": rank,
                    "validity": "accepted", "evidence_strength": "weak",
                    "resolution_evidence": "not_used_as_accuracy_evidence", "evidence_used": ["execution_metadata"],
                    "score_evidence": {key: ["mock evidence"] for key in components},
                    "scores": {**components, "total": sum(components.values())},
                    "strengths": [], "weaknesses": [], "warnings": []} for rank, cid in enumerate(ids, 1)]}
    else:
        raise AssertionError(stage)
    content = answer if isinstance(answer, str) else json.dumps(answer)
    return {"choices": [{"message": {"content": content}}], "model": payload["model"],
            "usage": {"prompt_tokens": 100, "completion_tokens": 100, "total_tokens": 200}}, f"mock-{stage}"


def main():
    with TemporaryDirectory(prefix="revision_smoke_") as temporary:
        args = SimpleNamespace(output=Path(temporary), model="gpt-4.1-2025-04-14", tokens=32000,
                               temperature=.2, plans=2, candidates=2, restarts=1, coarse_retries=0, dense_retries=0, max_steps=4,
                               solver_timeout=20, retry_infrastructure=False,
                               selection_reserve=1000, one_shot_estimate=200)
        with (runner.WORK/"config/jobs.csv").open() as file:
            rows = [row for row in csv.DictReader(file) if row["phase"] == "pilot" and row["problem_id"] == PROBLEM]
        hashes = []
        for row in rows:
            _, state, _ = runner.run_job(row, args, mock_provider)
            result = json.loads((args.output/row["job_id"]/"attempt_001/result.json").read_text())
            assert state == "pass", result
            assert result["token_total"] == 200*result["api_calls"]
            assert result["private_evaluation"]["relative_l2"] < .01
            hashes.append(result["public_task_sha256"])
            assert runner.run_job(row, args, mock_provider)[2] == "existing"
        assert len(hashes) == 3 and len(set(hashes)) == 1
        plans = json.loads(next(args.output.glob("pilot__*__multi_full__00/attempt_001/plans.json")).read_text())
        assert plans["raw_plan_count"] == 2 and len(plans["plans"]) == 1 and plans["dedup_dropped"]
        samples = json.loads(next(args.output.glob("pilot__*__one_shot_bok__00/attempt_001/one_shot_samples.json")).read_text())
        assert samples["samples"] == 4, samples
        multi = next(args.output.glob("pilot__*__multi_full__00/attempt_001"))
        phases = sorted(path.name for path in multi.glob("plan_*_r1_*"))
        assert any("_coarse_0" in name for name in phases) and any("_dense_0" in name for name in phases), phases
        coarse_request = json.loads(next(multi.glob("plan_*_r1_coarse_0/request.json")).read_text())
        assert coarse_request["plan"]["spatial_discretization"]["Nx"] == 16, coarse_request["plan"]
        args.tokens = 64
        row = {**rows[0], "job_id": "smoke_budget_limit"}
        assert runner.run_job(row, args, mock_provider)[1] == "budget_exhausted"
        print("Offline smoke passed for both arms, shared inputs, the private score, restart and the token cutoff.")


if __name__ == "__main__":
    main()
