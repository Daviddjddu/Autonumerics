"""Supplementary tables of the equal-budget runs: thresholds and passes per problem."""
import numpy as np, no_diagnostics_analysis as n, auto_c_analysis_core as c
from plot_equal_budget import PROBLEMS
A = {"AutoNumerics": c.auto("multi_abc"), "Pipeline candidates, no diagnostics": n.load(n.NEW/"selector_no_diagnostics","multi_no_diagnostics"), "Pipeline candidates, A+B": c.auto("multi_ab"),
     "Single agent": n.load(n.NEW/"matched_no_diagnostics","single_agent_matched_no_diagnostics"), "Single agent with diagnostics": n.load(n.SINGLE/"matched_budget","single_agent_matched"),
     "One-shot, LLM choice": n.load(n.NEW/"selector_no_diagnostics","one_shot_no_diagnostics"), "One-shot, A+B": c.auto("one_shot_ab"), "One-shot + selector": c.auto("one_shot_abc"), "One-shot + selector, manual C": n.load(n.SHOT/"matched_budget","one_shot_matched")}
def ok(r, lim):
    e = r.get("private_evaluation") or {}
    v = max(e.get("relative_l2", np.inf), e.get("relative_interface_error") or 0); return v <= lim
for k, D in A.items():
    print(f"{k:38s}", " ".join(f"{100*np.mean([ok(r,t) for r in D.values()]):5.1f}" for t in (1e-3,3e-3,1e-2,3e-2,1e-1)), "|", [sum(n.ok(D[p,t],None) for t in range(1,11)) for p,_ in PROBLEMS], len(D))
