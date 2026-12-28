"""Within-problem AUC (pass vs fail) of each diagnostic, with automatic and hand-written layer C on the same candidates. Local."""
import json, math, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import auto_selector as a
from post_run_analysis import stratified_auc
S = {"with_ablation": True, "ablation": "../server_results_20261220/paper_revision_work/runs/realtime", "main": "../server_results_20261220/paper_revision_work/runs/realtime",
     "matched": "../server_results_one_shot_extra_20261229/paper_revision_work/runs/matched_budget"}
def num(x):
    return float(x) if isinstance(x, (int, float)) and math.isfinite(x) else None
def one(job):
    warnings.simplefilter("ignore")
    pool, problem, trial = job
    arch = a.archive_of(S, *job); cands, stored = a.load_pool(arch); new = json.loads(a.evidence_path(*job).read_text())["evidence"]; rows = []
    for name, run, *_ in cands:
        if name not in new: continue
        try: ok = bool(a.runner.score(problem, run / "solver_output.npz")["passed"])
        except (ValueError, KeyError, OSError): ok = False
        A = new[name]["numerical_diagnostics"]["available"]; H = ((stored.get(name) or {}).get("numerical_diagnostics") or {}).get("available", {})
        c = A.get("public_problem_checks", {}); h = H.get("public_problem_checks") or {}
        res = [num(v["term_balanced_relative_residual"]) for v in c.get("pde_residual", {}).values()]
        old = h.get("steady_pde_residual") or H.get("time_direction_pde_residual") or {}
        bc = [num(v) for v in c.get("boundary_conditions", {}).values()]; hb = [num(v) for v in h.get("boundary_conditions", {}).values()]
        top = lambda v: max(v) if v and None not in v else None
        rows.append(dict(pool=pool, problem=problem, trial=trial, name=name, **{"pass": ok}, auto_residual=top(res), hand_residual=num(old.get("term_balanced_relative_residual")), auto_boundary=top(bc), hand_boundary=top(hb)))
    return rows
if __name__ == "__main__":
    with ProcessPoolExecutor(6) as p: rows = [r for g in p.map(one, a.panel_jobs(S), chunksize=4) for r in g]
    json.dump(rows, open("tables/evidence_auto_c.json", "w"))
    groups = {"multi": ["multi"], "one-shot matched": ["one_shot"], "ablations": ["no_planner_guidance", "no_deterministic_gate", "no_selector_guidance"]}
    groups["all"] = sum(groups.values(), [])
    for g, pools in groups.items():
        sub = [r for r in rows if r["pool"] in pools]; print(f"\n{g}: {len(sub)} candidates, {sum(r['pass'] for r in sub)} passing")
        for kind in ("residual", "boundary"):
            for w in ("hand_", "auto_"):
                v = [r for r in sub if r[w+kind] is not None]; auc, n = stratified_auc(v, w+kind); print(f"   {w+kind:15s} AUC {auc if auc is None else round(auc,3)}  n={len(v)} pairs={n}")
            both = [r for r in sub if r["hand_"+kind] is not None and r["auto_"+kind] is not None]
            print("    same candidates:", len(both), [round(stratified_auc(both, w+kind)[0] or 0, 3) for w in ("hand_", "auto_")])
