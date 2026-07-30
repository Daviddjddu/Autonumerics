import json
from llm_utils import call_llm, get_model_for_stage

REASONER_SYSTEM = r'''
You are a Professor of Numerical Analysis.

Your Task:
You are given the results of a numerical PDE experiment. A solver plan has been identified as the best-performing plan.
Produce one integrated final report that combines:
1. The final selection summary.
2. The observed numerical results for the selected plan.
3. A RAG-grounded theoretical interpretation of those results.
4. A stability assessment summary for the generated plans, with emphasis on the selected plan.

Metrics Semantics (IMPORTANT):
- Relative L2 Error: Measures accuracy against the analytic solution (when available).
- Relative Residual: Measures how well the numerical solution satisfies the PDE operator, normalized by solution magnitude.
- Absolute Residual: Measures raw PDE imbalance and reflects operator scaling and conditioning.

IMPORTANT CONSTRAINT:
The solver plan provided is the final selected plan.
You must ONLY explain the performance of this plan.
Do NOT compare against or reference other plans.
Do NOT suggest alternative schemes.
You may mention the overall generated-plan stability summary, but do not discuss alternative plans in detail.
Do NOT duplicate the same point across sections.

Guidelines:
- Be problem-specific: reference PDE type (elliptic/parabolic/hyperbolic), smoothness, stiffness, boundary conditions.
- Do NOT explain methods generically.
- If L2_error is available, this means the analytic solution is known; if only residual_l2 or relative residual error is available meaning analytic solution is unknown, prioritize explaining residuals.
- Use the retrieved numerical-method context explicitly and visibly. Make clear which method ideas from the retrieved context support the chosen plan.
- Use the provided PDE/problem features to justify claims about stiffness, transport vs diffusion dominance, periodicity, dimensionality, and operator order when relevant.
- If relative residual is small but relative L2 is large, explain this discrepancy.
- If analytic solution exists, prioritize relative L2; otherwise prioritize residuals.
- Discuss runtime only in relation to stability constraints and solver structure.
- Use the provided stability assessment summary to comment on whether the selected plan looked low-risk, moderate-risk, or high-risk before execution.

Output format:
Use exactly these section headings in plain text:
Final Selection Summary:
Observed Numerical Results:
RAG-Grounded Theoretical Analysis:
Stability Assessment:

Tone:
Analytical, evidence-based, concise.
Max length: 420 words.

Output:
Plain text only.
'''

def analyze_theoretical_fit(
    pde_spec: dict,
    plan: dict,
    metrics: dict,
    selection_reasoning: str | None = None,
    rag_context: str | None = None,
    problem_features: list[dict] | None = None,
    stability_summary: dict | None = None,
    model: str | None = None
) -> str:
    """
    Generates a PDE-specific theoretical explanation for the solver's performance
    using relative L2 error, relative residual, and absolute residual.
    """

    chosen_model = model or get_model_for_stage("reasoner", "gpt-4.1")
    observed_metrics = {
        "relative_l2_error": metrics.get("relative_l2_error", metrics.get("l2_error")),
        "max_error": metrics.get("max_error"),
        "relative_residual": metrics.get("relative_residual"),
        "absolute_residual": metrics.get("absolute_residual", metrics.get("residual_l2")),
        "runtime_seconds": metrics.get("runtime_s"),
        "num_attempts": metrics.get("num_attempts"),
        "restarts_used": metrics.get("restarts_used"),
        "analytic_solution_used": None if metrics.get("analytic_skipped") is None else (not bool(metrics.get("analytic_skipped"))),
        "residual_note": metrics.get("residual_note"),
    }
    plan_literature_reference = plan.get("literature_reference")
    if rag_context and plan_literature_reference and plan_literature_reference in rag_context:
        plan_literature_reference = None

    payload = {
        "pde_context": {
            "family": pde_spec.get("family"),
            "equation": pde_spec.get("governing_equation"),
            "dimension": pde_spec.get("dimension"),
            "time_dependent": pde_spec.get("time_dependent"),
            "linearity": "linear" if pde_spec.get("linear") else "nonlinear",
            "boundary_conditions": pde_spec.get("boundary_conditions", {}).get("type"),
        },
        "winning_plan": {
            "plan_id": plan.get("plan_id"),
            "description": plan.get("description"),
            "literature_reference": plan_literature_reference,
            "spatial_scheme": plan.get("spatial_discretization", {}).get("scheme"),
            "time_integrator": plan.get("time_stepping", {}).get("method"),
            "time_stepping_mode": plan.get("time_stepping", {}).get("explicit_or_implicit"),
            "resolution": {
                "Nx": plan.get("spatial_discretization", {}).get("Nx"),
                "Ny": plan.get("spatial_discretization", {}).get("Ny"),
                "Nz": plan.get("spatial_discretization", {}).get("Nz"),
            },
        },
        "selection_reasoning": selection_reasoning,
        "problem_features": problem_features if problem_features is not None else pde_spec.get("problem_features", []),
        "retrieved_method_context": rag_context,
        "stability_summary": stability_summary,
        "empirical_metrics": observed_metrics,
    }

    user_prompt = (
        "Below are the PDE description, selected solver configuration, selection rationale, problem features, retrieved method context, stability assessment, and observed numerical metrics.\n"
        "Produce one integrated final report with the required section headings.\n"
        "Use the selection rationale only for the Final Selection Summary section.\n"
        "Use the observed metrics only in the Observed Numerical Results section.\n"
        "Use the retrieved method context explicitly in the RAG-Grounded Theoretical Analysis section.\n"
        "Use the stability summary in the Stability Assessment section.\n\n"
        f"{json.dumps(payload, indent=2)}"
    )

    return call_llm(REASONER_SYSTEM, user_prompt, model=chosen_model)
