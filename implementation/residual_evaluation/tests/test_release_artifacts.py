import json
import math
import re
import tempfile
import unittest
from pathlib import Path
from typing import Any

from generate_summary_tables import run as generate_summary_tables


REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_ROOT = REPO_ROOT / "results" / "paper_result_0711"

SOLUTION_ONLY_KEYS = {
    "analytic_solution",
    "exact_solution",
    "closed_form_solution",
    "true_solution",
    "manufactured_solution",
    "analytic_solution_present",
    "exact_solution_present",
    "manufactured_solution_present",
    "analytic_solution_status",
    "analytic_solution_source_text",
}
SOLUTION_TEXT = re.compile(
    r"\b(?:exact|analytic|closed[- ]form|true|manufactured)\s+solution\b|"
    r"\bsolution\s+is\s+given\s+by\b",
    re.IGNORECASE,
)


def _walk(value: Any, path: str = "$"):
    if isinstance(value, dict):
        for key, item in value.items():
            yield f"{path}.{key}", key, item
            yield from _walk(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _walk(item, f"{path}[{index}]")


class ReleaseArtifactContractTests(unittest.TestCase):
    def test_authoritative_table_bundle_has_all_reported_sections(self):
        table_path = RESULTS_ROOT / "residual_evaluation" / "tables" / "summary_tables.json"
        tables = json.loads(table_path.read_text(encoding="utf-8"))
        expected = {
            "original24_main",
            "original24_stability",
            "original24_coarse_to_fine",
            "hard25",
            "codepde5",
            "direct_gpt",
        }
        self.assertTrue(expected.issubset(tables))
        self.assertEqual(tables["original24_main"]["total"], 24)
        self.assertEqual(len(tables["original24_main"]["rows"]), 24)
        self.assertEqual(len(tables["codepde5"]["rows"]), 5)
        self.assertEqual(tables["codepde5"]["reportable_count"], 4)
        self.assertEqual(tables["codepde5"]["excluded_count"], 1)
        darcy = next(
            row
            for row in tables["codepde5"]["rows"]
            if row["problem_id"]
            == "codepde_darcy_2d_dirichlet_zero_rhs1_batch_coeff"
        )
        self.assertFalse(darcy["reportable"])
        self.assertIn("not positivity-preserving", darcy["exclusion_reason"])
        self.assertIsNone(darcy["term_balanced_relative_residual"])
        self.assertEqual(
            darcy["retained_evaluation_record"],
            "residual_evaluation/evaluations/codepde5/summary.json",
        )
        self.assertEqual(len(tables["direct_gpt"]["rows"]), 24)

    def test_regenerated_tables_keep_darcy_as_nonreportable_provenance(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_root = Path(temp_dir) / "tables"
            output_path = generate_summary_tables(
                RESULTS_ROOT,
                output_root,
            )
            tables = json.loads(output_path.read_text(encoding="utf-8"))
            darcy = next(
                row
                for row in tables["codepde5"]["rows"]
                if row["problem_id"]
                == "codepde_darcy_2d_dirichlet_zero_rhs1_batch_coeff"
            )
            self.assertFalse(darcy["reportable"])
            self.assertIsNone(darcy["term_balanced_relative_residual"])
            self.assertEqual(tables["codepde5"]["reportable_count"], 4)
            markdown = (output_root / "summary_tables.md").read_text(
                encoding="utf-8"
            )
            latex = (output_root / "summary_tables.tex").read_text(
                encoding="utf-8"
            )
            self.assertNotIn("| Darcy 2D |", markdown)
            self.assertNotIn("Darcy 2D &", latex)
            self.assertIn("not positivity-preserving", markdown)
            self.assertIn("not positivity-preserving", latex)

            raw_evaluation = json.loads(
                (
                    RESULTS_ROOT
                    / "residual_evaluation"
                    / "evaluations"
                    / "codepde5"
                    / "summary.json"
                ).read_text(encoding="utf-8")
            )
            raw_darcy = next(
                row
                for row in raw_evaluation["results"]
                if row["problem_id"]
                == "codepde_darcy_2d_dirichlet_zero_rhs1_batch_coeff"
            )
            self.assertAlmostEqual(
                raw_darcy["term_balanced_relative_residual"],
                0.9997859210756904,
            )

    def test_saved_solver_visible_specs_contain_no_solution_answer_keys(self):
        paths = list(RESULTS_ROOT.rglob("solver_visible_pde_spec.json"))
        paths.extend(RESULTS_ROOT.rglob("saved_solver_*_pde_spec.json"))
        self.assertGreater(len(paths), 0)
        for artifact_path in paths:
            data = json.loads(artifact_path.read_text(encoding="utf-8"))
            for value_path, key, value in _walk(data):
                self.assertNotIn(key, SOLUTION_ONLY_KEYS, f"{artifact_path}: {value_path}")
                if isinstance(value, str):
                    self.assertIsNone(
                        SOLUTION_TEXT.search(value),
                        f"{artifact_path}: solution-only text at {value_path}",
                    )

    def test_saved_time_dependent_plans_match_frozen_pde_time_span(self):
        experiment_roots = [
            RESULTS_ROOT / "original24_main_pipeline",
            RESULTS_ROOT / "original24_stability_ablation",
            RESULTS_ROOT / "original24_coarse_to_fine_ablation",
            RESULTS_ROOT / "hard25_stability_ablation",
            RESULTS_ROOT / "hard25_coarse_to_fine_ablation",
            RESULTS_ROOT / "codepde_data_derived_5_main_pipeline",
        ]
        checked = 0
        for experiment_root in experiment_roots:
            for spec_path in experiment_root.rglob("pde_spec.json"):
                spec = json.loads(spec_path.read_text(encoding="utf-8"))
                if not spec.get("time_dependent"):
                    continue
                time_span = spec.get("t_span", spec.get("time_span"))
                self.assertIsInstance(time_span, list, str(spec_path))
                self.assertEqual(len(time_span), 2, str(spec_path))
                expected_final_time = float(time_span[1])
                for artifact_path in spec_path.parent.glob("*.json"):
                    if artifact_path.name in {"pde_spec.json", "problem_catalog_entry.json"}:
                        continue
                    try:
                        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
                    except json.JSONDecodeError:
                        continue
                    for value_path, key, value in _walk(artifact):
                        if key != "time_stepping" or not isinstance(value, dict):
                            continue
                        if not ({"dt", "Nt", "t_final"} & value.keys()):
                            continue
                        self.assertIn("t_final", value, f"{artifact_path}: {value_path}")
                        self.assertTrue(
                            math.isclose(
                                float(value["t_final"]),
                                expected_final_time,
                                rel_tol=1.0e-9,
                                abs_tol=1.0e-9,
                            ),
                            (
                                f"{artifact_path}: {value_path}.t_final="
                                f"{value['t_final']} != {expected_final_time}"
                            ),
                        )
                        checked += 1
        self.assertGreater(checked, 0)

    def test_blind_evaluator_has_one_selection_per_released_pool(self):
        blind_root = RESULTS_ROOT / "blind_evaluator"
        original = list((blind_root / "outputs" / "main").glob("*/blind_selection.json"))
        codepde = list((blind_root / "codepde5" / "outputs" / "main").glob("*/blind_selection.json"))
        self.assertEqual(len(original), 24)
        self.assertEqual(len(codepde), 5)
        all_paths = original + codepde
        self.assertEqual(len(all_paths), len({path.parent.name for path in all_paths}))


if __name__ == "__main__":
    unittest.main()
