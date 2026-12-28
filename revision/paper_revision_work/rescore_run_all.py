"""Replay the 24-problem candidate pools and the direct GPT solvers. usage: rescore_run_all.py light|heavy workers"""
import glob, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
W = Path(__file__).resolve().parent; A = W.parent / "AutoNumerics_V1/release/results/paper_result_0711"; O = W / "runs/rescore_20261230/outputs"
HEAVY = ("helmholtz_5d", "maxwell_3d", "gray_scott"); jobs = []
for d in sorted((A / "original24_main_pipeline").glob("*/code/*")):
    r = sorted(d.glob("saved_solver_Dense_R*_run.py")); q = d.parent.parent.name
    if r: b = str(r[-1])[:-7]; jobs.append((q, f"pipeline__{q}__{d.name[5:]}", r[-1], b + "_pde_spec.json", b + "_plan.json"))
    else: print("no dense program", d)
for d in sorted(A.glob("direct_gpt_baselines/*/runs/*")):
    if (d / "generated_solver.py").exists(): jobs.append((d.name, f"{d.parent.parent.name[:11].replace('.', '')}__{d.name}", d / "generated_solver.py", d / "solver_visible_pde_spec.json", d / "direct_plan.json"))
jobs = [j for j in jobs if j[0].startswith(HEAVY) == (sys.argv[1] == "heavy")]
def run(j):
    out = O / (j[1] + ".npz"); err = O / (j[1] + ".err")
    if out.exists() or err.exists(): return
    try:
        p = subprocess.run([sys.executable, str(W / "rescore_run_one.py"), *map(str, j[2:]), str(out)], capture_output=True, text=True, timeout=150, env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}, cwd=O)
        if p.returncode: err.write_text(f"exit {p.returncode}\n" + p.stderr[-1500:])
    except subprocess.TimeoutExpired: err.write_text("timeout 150 s")
with ThreadPoolExecutor(int(sys.argv[2])) as ex: list(ex.map(run, jobs))
print(sys.argv[1], len(jobs), "jobs done")
