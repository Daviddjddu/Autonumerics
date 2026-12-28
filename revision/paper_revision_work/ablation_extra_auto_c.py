"""Ablation trials 4-10 (server run 2026-12-30): final selection with layers A, B and the generated layer C.

Same tables, evidence code, selector prompt and model as for trials 1-3 (auto_selector.py); separate output directory.
  python3 ablation_extra_auto_c.py evidence          # local, no API
  python3 ablation_extra_auto_c.py select            # 126 selections, needs OPENAI_API_KEY; safe to restart
  python3 ablation_extra_auto_c.py status
"""
import collections, json, os, shutil, sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
WORK = Path(__file__).resolve().parent
NEW = WORK / "runs/auto_layer_c_v2_ablation_extra"
os.environ["AUTO_LAYER_C_OUT"] = str(NEW)
import auto_selector as a
ROOT = WORK.parent / "server_results_ablation_extra_20261230/paper_revision_work/runs/realtime_ablation_extra"
S = {"main": str(ROOT), "ablation": str(ROOT), "matched": str(ROOT), "with_ablation": True}
JOBS = [j for j in a.panel_jobs(S) if a.POOLS[j[0]][0] == "ablation"]


def results():
    out = {}
    for pool, problem, trial in JOBS:
        done = sorted((NEW / f"selection/panel/auto__{problem}__{pool}_abc__{trial:02}").glob("attempt_*/result.json"))
        out[pool, problem, trial] = json.loads(done[-1].read_text()) if done else {"status": "missing"}
    return out


def status():
    print(len(JOBS), "pools;", sum(a.evidence_path(*j).is_file() for j in JOBS), "with evidence;",
          dict(collections.Counter(r["status"] for r in results().values())))


if __name__ == "__main__":
    assert len(JOBS) == 126, len(JOBS)
    command = sys.argv[1]
    if command == "evidence":
        if not (NEW / "tables").is_dir():
            shutil.copytree(WORK / "runs/auto_layer_c_v2/tables", NEW / "tables")
        with ProcessPoolExecutor(5) as pool:
            for future in as_completed([pool.submit(a.panel_evidence, j, S, a.table_of("panel", j[1])) for j in JOBS]):
                print(*future.result(), flush=True)
    elif command == "select":
        if not os.environ.get("OPENAI_API_KEY"):
            sys.exit("Configure OPENAI_API_KEY first")
        assert all(a.evidence_path(*j).is_file() for j in JOBS), "run evidence first"
        a.runner.multi_agent = a.dispatch
        output = NEW / "selection/panel"
        output.mkdir(parents=True, exist_ok=True)
        args = a.matched.runner_args(output, None, None, retry_infrastructure=True)
        args.sources = S
        rows = [{"job_id": f"auto__{p}__{c}_abc__{t:02}", "phase": "matched", "problem_id": p, "condition": f"{c}_abc", "trial": t}
                for c, p, t in JOBS]
        with ThreadPoolExecutor(3) as pool:
            for future in as_completed([pool.submit(a.runner.run_job, r, args, a.checked(a.runner.request_provider)) for r in rows]):
                print(*future.result(), flush=True)
    status()
