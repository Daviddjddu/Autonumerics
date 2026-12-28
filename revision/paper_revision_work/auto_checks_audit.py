"""Private, after-the-fact audit of the automatic layer C: what do its checks say about solvers that pass the reference test?
Local, no API. Uses reference errors, so it runs only on finished tables and never feeds back into them.
"""
import collections, json, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import auto_selector as a
from matched_budget import runner

FOLDER = a.OUT / "evidence"


def numbers(report):
    out = {f"BC {k}": v for k, v in report.get("boundary_conditions", {}).items()}
    out.update({f"residual {k}": v["term_balanced_relative_residual"] for k, v in report.get("pde_residual", {}).items()})
    for k, v in report.get("conservation_and_dissipation", {}).items():
        c = v["change_over_initial_magnitude"]
        out[f"integral {k} ({v['expected_behaviour']})"] = {"conserved": abs(c), "non_increasing": max(c, 0), "non_decreasing": max(-c, 0)}[v["expected_behaviour"]]
    out.update({f"bounds {k}": v["excursion_over_field_scale"] for k, v in report.get("solution_bounds", {}).items()})
    return out


def pool(path):
    warnings.simplefilter("ignore")
    problem = path.stem.rsplit("__", 1)[0]
    data, rows = json.loads(path.read_text()), []
    for name, item in data["evidence"].items():
        report = item["numerical_diagnostics"]["available"].get("public_problem_checks", {})
        runs = [d for d in Path(data["archive"]).glob(f"{name}_r*_dense_*") if (d / "solver_output.npz").is_file()] or \
               [d for d in Path(data["archive"]).glob(f"{name}*") if (d / "solver_output.npz").is_file()]
        try:
            passed = runner.score(problem, runs[0] / "solver_output.npz")["passed"]
        except Exception as error:
            passed = f"{type(error).__name__}: {error}"[:80]
        rows.append((problem, passed, numbers(report)))
    return rows


def table(rows):
    data, unknown = collections.defaultdict(lambda: {True: [], False: []}), collections.Counter()
    for problem, passed, values in rows:
        if not isinstance(passed, bool):
            unknown[passed] += 1
            continue
        for key, value in values.items():
            data[problem, key][passed].append(value)
    if unknown:
        print("not scored:", dict(unknown))
    last = None
    for (problem, key), v in sorted(data.items()):
        if problem != last:
            print(f"\n{problem}")
            last = problem
        show = lambda x: f"{np.median(x):8.1e} ({min(x):.0e}-{max(x):.0e}) n={len(x)}" if x else "-"
        print(f"   {key[:62]:62s} correct {show(v[True]):38s} wrong {show(v[False])}")


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as workers:
        rows = [r for group in workers.map(pool, sorted((FOLDER / "multi").glob("*.json")), chunksize=4) for r in group]
    print("=== 12-problem panel, multi-agent pools"); table(rows)
    if (FOLDER / "original24").is_dir():
        from reselect_original24 import aliases, frozen_errors
        errors, _ = frozen_errors()
        rows = []
        for path in sorted((FOLDER / "original24").glob("*.json")):
            names = aliases(path.stem)
            for alias, report in json.loads(path.read_text()).items():
                e = errors[path.stem].get(names[alias])
                rows.append((path.stem, bool(e is not None and e <= 1e-2), numbers(report)))
        print("\n=== main benchmark, 24 pools"); table(rows)
