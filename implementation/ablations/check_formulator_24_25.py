import argparse
import datetime as _dt
import json
from pathlib import Path

from formulator_v3 import formulate_problem
from llm_utils import format_api_cost_report, get_api_cost_report, reset_api_cost_tracker
from problem_lists_0125 import get_problem_by_id, list_problem_ids


def _save_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _catalog_ids() -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for catalog in ("original24", "hard25"):
        for problem_id in list_problem_ids(catalog):
            key = f"{catalog}:{problem_id}"
            if key in seen:
                continue
            seen.add(key)
            pairs.append((catalog, problem_id))
    return pairs


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run only the formulator over original24 + hard25 and save pass/fail outputs."
    )
    parser.add_argument("--output-root", default="outputs/formulator_validation_24_25")
    parser.add_argument("--model", default=None, help="Override formulator model.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stop-on-fail", action="store_true")
    args = parser.parse_args()

    timestamp = _dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = Path(args.output_root) / f"formulator_smoke_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    reset_api_cost_tracker()
    rows: list[dict] = []
    pairs = _catalog_ids()
    print(f"[Formulator smoke] total={len(pairs)} output={out_dir}", flush=True)

    for index, (catalog, problem_id) in enumerate(pairs, start=1):
        print(f"[{index:02d}/{len(pairs)}] {catalog}: {problem_id}", flush=True)
        problem = get_problem_by_id(problem_id, which=catalog)
        problem_dir = out_dir / catalog / problem_id
        problem_dir.mkdir(parents=True, exist_ok=True)
        _save_json(problem_dir / "problem_catalog_entry.json", problem)

        try:
            spec = formulate_problem(problem["description"], seed=args.seed, model=args.model)
            _save_json(problem_dir / "pde_spec.json", spec)
            row = {
                "catalog": catalog,
                "problem_id": problem_id,
                "status": "success",
                "time_dependent": spec.get("time_dependent"),
                "t_span": spec.get("t_span"),
                "final_time": spec.get("final_time"),
                "analytic_solution_status": spec.get("analytic_solution_status"),
                "missing_required_information": spec.get("missing_required_information") or [],
            }
            print(
                f"  success t_span={row['t_span']} analytic={row['analytic_solution_status']}",
                flush=True,
            )
        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}"
            (problem_dir / "error.txt").write_text(error_text, encoding="utf-8")
            row = {
                "catalog": catalog,
                "problem_id": problem_id,
                "status": "failed",
                "error": error_text,
            }
            print(f"  FAILED {error_text[:240]}", flush=True)
            if args.stop_on_fail:
                rows.append(row)
                _save_json(out_dir / "summary.json", rows)
                _save_json(out_dir / "api_cost_report.json", get_api_cost_report())
                print(format_api_cost_report(prefix="[Formulator smoke cost]"), flush=True)
                return 1

        rows.append(row)
        _save_json(out_dir / "summary.json", rows)

    _save_json(out_dir / "api_cost_report.json", get_api_cost_report())
    failed = [row for row in rows if row["status"] != "success"]
    print(f"[Formulator smoke] success={len(rows)-len(failed)} failed={len(failed)}", flush=True)
    if failed:
        print("[Formulator smoke] failed problems:", flush=True)
        for row in failed:
            print(f"  - {row['catalog']}: {row['problem_id']}", flush=True)
    print(format_api_cost_report(prefix="[Formulator smoke cost]"), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
