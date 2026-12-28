"""Quality safeguard of the coarse-to-fine ablation under the uniform score: the solver finally selected in each branch, 24 problems."""
import json, subprocess, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import rescore_score as rs
W = Path(__file__).resolve().parent; A = W.parent/"AutoNumerics_V1/release/results/paper_result_0711/original24_coarse_to_fine_ablation"; O = W/"runs/rescore_20261230/c2f"
def one(job):
    q, b = job; d = A/q; best = json.load(open(d/f"final_decision_{b}.json"))["best_plan_id"]; e = {i["plan_id"]: i for i in json.load(open(d/f"evaluated_plans_{b}.json"))}[best]
    m = e.get("metrics") or {}; old = m.get("l2_error") if m.get("l2_error") is not None else m.get("relative_residual"); out = O/f"{q}__{b}.npz"
    code = sorted((d/f"code/plan_{best}/{b}").glob("code_Dense_R*_final.py"))
    if not code: return q, b, best, old, None, "no program"
    if not out.exists():
        spec = json.load(open(d/"pde_spec.json"))
        if q.startswith("schro"): spec["domain"]["bounds"]["x"] = [0., 2*np.pi]
        (O/f"{q}__{b}_s.json").write_text(json.dumps(spec)); (O/f"{q}__{b}_p.json").write_text(json.dumps(e["plan"]))
        try: r = subprocess.run([sys.executable, "rescore_run_one.py", str(code[-1]), str(O/f"{q}__{b}_s.json"), str(O/f"{q}__{b}_p.json"), str(out)], capture_output=True, text=True, timeout=150, cwd=W)
        except subprocess.TimeoutExpired: return q, b, best, old, None, "timeout"
        if r.returncode or not out.exists(): return q, b, best, old, None, r.stderr.strip()[-150:]
    v, note = rs.score(q, np.load(out)); return q, b, best, old, v, note
if __name__ == "__main__":
    rs.references(); jobs = [(d.name, b) for d in sorted(A.iterdir()) if (d/"pde_spec.json").exists() for b in ("coarse_to_dense", "direct_dense")]
    with ThreadPoolExecutor(5) as p: res = list(p.map(one, jobs))
    json.dump(res, open(O/"scores.json", "w"), indent=1, default=str)
    for r in res: print(f"{r[0][:36]:36s} {r[1]:15s} {str(r[2])[:42]:42s} old {r[3]} new {r[4]} {'' if r[4] is not None and 'missing' not in r[5] else r[5]}")
    for b in ("coarse_to_dense", "direct_dense"): print(b, "old", sum(isinstance(r[3], float) and r[3] <= 1e-2 for r in res if r[1] == b), "new", sum(r[4] is not None and r[4] <= 1e-2 for r in res if r[1] == b), "of", sum(r[1] == b for r in res))
