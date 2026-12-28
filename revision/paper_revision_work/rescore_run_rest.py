"""Replay the pool candidates archived without a saved_solver script (same lookup as reselect_original24.program)."""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from reselect_original24 import program, ARCHIVE
W = Path(__file__).resolve().parent; O = W / "runs/rescore_20261230/outputs"; I = O.parent / "inputs"; I.mkdir(exist_ok=True)
def run(j):
    q, pid = j; name = f"pipeline__{q}__{pid}"; out = O / f"{name}.npz"; err = O / f"{name}.err"
    if out.exists() or err.exists(): return
    p = program(q, pid)
    if p is None: err.write_text("no program passed the target-resolution run"); return
    s, l = I / f"{name}_spec.json", I / f"{name}_plan.json"; s.write_text(json.dumps(p[1])); l.write_text(json.dumps(p[2]))
    try:
        r = subprocess.run([sys.executable, str(W / "rescore_run_one.py"), str(p[0]), str(s), str(l), str(out)], capture_output=True, text=True, timeout=100, env={**os.environ, "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}, cwd=O)
        if r.returncode: err.write_text(f"exit {r.returncode}\n" + r.stderr[-1500:])
    except subprocess.TimeoutExpired: err.write_text("timeout 100 s")
jobs = [(q.name, d.name[5:]) for q in sorted(ARCHIVE.iterdir()) if (q / "code").is_dir() for d in sorted((q / "code").iterdir()) if d.is_dir() and not list(d.glob("saved_solver_Dense_R*_run.py"))]
with ThreadPoolExecutor(5) as ex: list(ex.map(run, jobs))
print(len(jobs))
