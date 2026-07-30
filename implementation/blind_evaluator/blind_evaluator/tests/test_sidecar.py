from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from blind_evaluator.blind_evaluator_agent import evaluate_bundle
from blind_evaluator.agent_blind_evaluator import evaluate_bundle as evaluate_agent_bundle
from blind_evaluator.agent_blind_evaluator import load_system_prompt, prompt_sha256
from blind_evaluator.integrity import build_manifest, verify_manifest
from blind_evaluator.read_existing_artifacts import iter_problem_artifacts, load_problem_bundle
from blind_evaluator.solver_replay_timing import _replay
from blind_evaluator.run_blind_evaluator import _write_json_exclusive, run
from blind_evaluator.run_blind_evaluator_batch import prepare as prepare_batch
from blind_evaluator.sanitize_inputs import assert_no_oracle_code_access, assert_no_oracle_leakage, sanitize_pde_spec
from blind_evaluator_analysis.compare_existing_and_blind import compare
from blind_evaluator_analysis.report_blind_selected_error_rank import report


class BlindEvaluatorSidecarTests(unittest.TestCase):
    def _make_problem(self, root: Path) -> Path:
        problem = root / "existing" / "toy_problem"
        code_dir = problem / "code" / "plan_plan_one"
        code_dir.mkdir(parents=True)
        (problem / "pde_spec.json").write_text(
            json.dumps(
                {
                    "id": "toy_problem",
                    "governing_equation": "u_t = u_xx",
                    "domain": {"x": [0, 1]},
                    "boundary_conditions": {"type": "Dirichlet", "values": {"x=0": 0, "x=1": 0}},
                    "initial_condition": "sin(pi*x)",
                    "t_span": [0, 1],
                    "analytic_solution": {"expression": "forbidden"},
                }
            ),
            encoding="utf-8",
        )
        (code_dir / "saved_solver_Dense_R1_run.py").write_text(
            "import numpy as np\n\ndef solve_pde(pde_spec, plan):\n    return {}\n", encoding="utf-8"
        )
        evaluated = [
            {
                "plan_id": "plan_one",
                "plan": {"plan_id": "plan_one", "description": "finite difference", "spatial_discretization": {}, "time_stepping": {}},
                "metrics": {"runtime_s": 1.0, "num_attempts": 1, "restarts_used": 0, "l2_error": 1e-9},
            },
            {
                "plan_id": "plan_two",
                "plan": {"plan_id": "plan_two", "description": "finite volume", "spatial_discretization": {}, "time_stepping": {}},
                "error": "timeout",
            },
        ]
        (problem / "evaluated_plans.json").write_text(json.dumps(evaluated), encoding="utf-8")
        (problem / "final_decision.json").write_text(json.dumps({"best_plan_id": "plan_one"}), encoding="utf-8")
        return problem

    def test_no_oracle_leakage_and_deterministic_randomization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            problem = self._make_problem(Path(tmp))
            bundle_a, map_a = load_problem_bundle(problem, seed=7)
            bundle_b, map_b = load_problem_bundle(problem, seed=7)
            self.assertEqual(bundle_a, bundle_b)
            self.assertEqual(map_a, map_b)
            assert_no_oracle_leakage(bundle_a, label="test bundle")
            self.assertNotIn("l2_error", json.dumps(bundle_a))
            self.assertIsNone(bundle_a["candidates"][0]["execution_facts"]["solver_execution_runtime_seconds"])
            self.assertNotIn("runtime_seconds", bundle_a["candidates"][0]["execution_facts"])

    def test_prose_oracle_terms_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            assert_no_oracle_leakage({"note": "The exact solution is known."}, label="prose leak")

    def test_pde_sanitizer_redacts_nested_oracle_derived_boundary_value(self) -> None:
        safe = sanitize_pde_spec(
            {
                "id": "toy",
                "boundary_conditions": {"type": "Dirichlet", "values": {"rho": "analytic_solution on boundary"}},
            }
        )
        self.assertEqual(safe["boundary_conditions"]["values"]["rho"], "<withheld_value>")
        self.assertTrue(safe["blind_input_limitations"])
        assert_no_oracle_leakage(safe, label="redacted test PDE")

    def test_code_guard_ignores_comment_but_rejects_executable_oracle_access(self) -> None:
        assert_no_oracle_code_access(
            "# analytic_solution is unavailable\ndef solve_pde(pde_spec, plan):\n    return {}\n",
            label="comment-only source",
        )
        with self.assertRaisesRegex(ValueError, "Oracle access"):
            assert_no_oracle_code_access(
                "def solve_pde(pde_spec, plan):\n    return pde_spec.get('analytic_solution')\n",
                label="unsafe source",
            )

    def test_stability_and_coarse_artifacts_remain_separate_pools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for condition in ("baseline", "no_pipeline_stability"):
                self._make_problem(root / condition)
                # _make_problem creates <root>/existing/toy_problem; convert this
                # compact fixture into the expected condition/problem layout.
                source = root / condition / "existing" / "toy_problem"
                target = root / condition / "toy_problem"
                target.parent.mkdir(parents=True, exist_ok=True)
                source.rename(target)
            pools = iter_problem_artifacts(root)
            self.assertEqual({scope for _, _, scope in pools}, {"baseline", "no_pipeline_stability"})

    def test_coarse_branches_remain_separate_pools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            problem = self._make_problem(root)
            evaluated = problem / "evaluated_plans.json"
            evaluated.rename(problem / "evaluated_plans_direct_dense.json")
            (problem / "evaluated_plans_coarse_to_dense.json").write_bytes(
                (problem / "evaluated_plans_direct_dense.json").read_bytes()
            )
            pools = iter_problem_artifacts(root / "existing")
            self.assertEqual({scope for _, _, scope in pools}, {"coarse_to_dense", "direct_dense"})

    def test_runner_rejects_unknown_problem_filter_before_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_problem(root)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(build_manifest(Path.cwd())), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Requested problem IDs"):
                run(
                    existing_results_root=root / "existing",
                    output_root=root / "outputs",
                    private_root=root / "private",
                    frozen_manifest=manifest,
                    seed=1,
                    mode="execution_metadata_baseline",
                    problem_ids=["not_a_problem"],
                )
            self.assertFalse((root / "outputs").exists())

    def test_reproducible_local_selection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle, _ = load_problem_bundle(self._make_problem(Path(tmp)), seed=11)
            self.assertEqual(evaluate_bundle(bundle), evaluate_bundle(bundle))

    def test_agent_evaluator_uses_sanitized_bundle_with_mock_requester(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle, _ = load_problem_bundle(self._make_problem(Path(tmp)), seed=11)

            def requester(**_: object) -> str:
                return json.dumps(
                    {
                        "selected_candidate_id": bundle["candidates"][0]["blind_candidate_id"],
                        "abstain": False,
                        "abstention_reason": None,
                        "equivalent_preferred_set": [bundle["candidates"][0]["blind_candidate_id"]],
                        "ranking": [
                            {
                                "candidate_id": bundle["candidates"][0]["blind_candidate_id"],
                                "validity": "accepted",
                                "evidence_strength": "moderate",
                                "scores": {
                                    "numerical_verification": 35,
                                    "method_pde_compatibility": 20,
                                    "implementation_fidelity": 15,
                                    "computational_efficiency": 4,
                                    "total": 74,
                                },
                                "relative_rank": 1,
                                "resolution_evidence": "not_used_as_accuracy_evidence",
                                "evidence_used": ["plan", "execution_metadata"],
                                "score_evidence": {
                                    "numerical_verification": ["execution metadata confirms completion"],
                                    "method_pde_compatibility": ["plan method matches the stated PDE type"],
                                    "implementation_fidelity": ["execution metadata supports a completed run"],
                                    "computational_efficiency": ["attempt count is available"],
                                },
                                "strengths": ["completed execution"],
                                "weaknesses": [],
                                "warnings": [],
                            },
                            {
                                "candidate_id": bundle["candidates"][1]["blind_candidate_id"],
                                "validity": "rejected",
                                "evidence_strength": "none",
                                "scores": {
                                    "numerical_verification": 0,
                                    "method_pde_compatibility": 0,
                                    "implementation_fidelity": 0,
                                    "computational_efficiency": 0,
                                    "total": 0,
                                },
                                "relative_rank": 2,
                                "resolution_evidence": "not_used_as_accuracy_evidence",
                                "evidence_used": ["execution_metadata", "execution_log_summary"],
                                "score_evidence": {
                                    "numerical_verification": ["failure metadata prevents verification"],
                                    "method_pde_compatibility": ["plan evidence is unavailable after failure"],
                                    "implementation_fidelity": ["execution failure is recorded"],
                                    "computational_efficiency": ["no valid efficiency claim after failure"],
                                },
                                "strengths": [],
                                "weaknesses": ["execution did not complete"],
                                "warnings": [],
                            },
                        ],
                        "selection_basis": ["completed execution and compatible method evidence"],
                        "global_warnings": [],
                    }
                )

            result = evaluate_agent_bundle(bundle, model="mock-model", requester=requester)
            self.assertEqual(result["selected_candidate_id"], bundle["candidates"][0]["blind_candidate_id"])
            self.assertEqual(result["ranking"][0]["scores"]["total"], 74)
            self.assertEqual(len(prompt_sha256()), 64)
            self.assertIn("Do not reward raw grid density", load_system_prompt())

    def test_agent_evaluator_rejects_legacy_flat_score_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle, _ = load_problem_bundle(self._make_problem(Path(tmp)), seed=11)

            def requester(**_: object) -> str:
                return json.dumps(
                    {
                        "selected_candidate_id": bundle["candidates"][0]["blind_candidate_id"],
                        "ranking": [{"candidate_id": bundle["candidates"][0]["blind_candidate_id"], "score": 80}],
                        "selection_confidence": 0.8,
                        "abstain": False,
                        "abstention_reason": None,
                    }
                )

            with self.assertRaisesRegex(ValueError, "missing fields"):
                evaluate_agent_bundle(bundle, model="mock-model", requester=requester)

    def test_agent_evaluator_allows_tied_relative_ranks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle, _ = load_problem_bundle(self._make_problem(Path(tmp)), seed=11)
            aliases = [candidate["blind_candidate_id"] for candidate in bundle["candidates"]]

            def requester(**_: object) -> str:
                ranking = []
                for alias in aliases:
                    ranking.append(
                        {
                            "candidate_id": alias,
                            "validity": "accepted",
                            "evidence_strength": "weak",
                            "scores": {
                                "numerical_verification": 10,
                                "method_pde_compatibility": 10,
                                "implementation_fidelity": 10,
                                "computational_efficiency": 1,
                                "total": 31,
                            },
                            "relative_rank": 1,
                            "resolution_evidence": "not_used_as_accuracy_evidence",
                            "evidence_used": ["plan", "execution_metadata"],
                            "score_evidence": {
                                "numerical_verification": ["available execution metadata is limited"],
                                "method_pde_compatibility": ["plan compatibility evidence is equivalent"],
                                "implementation_fidelity": ["implementation evidence is limited"],
                                "computational_efficiency": ["attempt information is equivalent"],
                            },
                            "strengths": [],
                            "weaknesses": [],
                            "warnings": [],
                        }
                    )
                return json.dumps(
                    {
                        "selected_candidate_id": aliases[0],
                        "abstain": False,
                        "abstention_reason": None,
                        "equivalent_preferred_set": aliases,
                        "ranking": ranking,
                        "selection_basis": ["equivalent available evidence"],
                        "global_warnings": [],
                    }
                )

            result = evaluate_agent_bundle(bundle, model="mock-model", requester=requester)
            self.assertEqual([item["relative_rank"] for item in result["ranking"]], [1, 1])

    def test_agent_evaluator_rejects_abstention_when_a_candidate_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle, _ = load_problem_bundle(self._make_problem(Path(tmp)), seed=11)
            aliases = [candidate["blind_candidate_id"] for candidate in bundle["candidates"]]

            def requester(**_: object) -> str:
                ranking = []
                for index, alias in enumerate(aliases, start=1):
                    ranking.append(
                        {
                            "candidate_id": alias,
                            "validity": "accepted" if index == 1 else "rejected",
                            "evidence_strength": "weak" if index == 1 else "none",
                            "scores": {
                                "numerical_verification": 1 if index == 1 else 0,
                                "method_pde_compatibility": 1 if index == 1 else 0,
                                "implementation_fidelity": 1 if index == 1 else 0,
                                "computational_efficiency": 1 if index == 1 else 0,
                                "total": 4 if index == 1 else 0,
                            },
                            "relative_rank": index,
                            "resolution_evidence": "not_used_as_accuracy_evidence",
                            "evidence_used": ["plan", "execution_metadata"],
                            "score_evidence": {
                                "numerical_verification": ["execution metadata is limited"],
                                "method_pde_compatibility": ["plan evidence is limited"],
                                "implementation_fidelity": ["implementation evidence is limited"],
                                "computational_efficiency": ["attempt information is limited"],
                            },
                            "strengths": [],
                            "weaknesses": [],
                            "warnings": [],
                        }
                    )
                return json.dumps(
                    {
                        "selected_candidate_id": None,
                        "abstain": True,
                        "abstention_reason": "insufficient diagnostics",
                        "equivalent_preferred_set": [],
                        "ranking": ranking,
                        "selection_basis": [],
                        "global_warnings": [],
                    }
                )

            with self.assertRaisesRegex(ValueError, "only when every candidate"):
                evaluate_agent_bundle(bundle, model="mock-model", requester=requester)


    def test_frozen_inputs_unchanged_by_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            problem = self._make_problem(root)
            before = build_manifest(root, excluded_top_level=set(), excluded_files=set())
            load_problem_bundle(problem, seed=1)
            after = verify_manifest(root, before)
            self.assertTrue(after["ok"], after)

    def test_comparison_is_read_only_and_separate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            problem = self._make_problem(root)
            label = "toy_smoke"
            blind = root / "blind" / "execution_metadata_baseline" / label / "main" / "toy_problem"
            blind.mkdir(parents=True)
            (blind / "blind_selection.json").write_text(
                json.dumps(
                    {
                        "problem_id": "toy_problem",
                        "selected_candidate_id": "candidate_A",
                        "abstain": False,
                        "mode": "execution_metadata_baseline",
                        "experiment_label": label,
                        "candidate_pool_scope": "main",
                    }
                ),
                encoding="utf-8",
            )
            private = root / "private" / "execution_metadata_baseline" / label / "main" / "alias_maps"
            private.mkdir(parents=True)
            (private / "toy_problem.json").write_text(
                json.dumps({"alias_to_original_candidate_id": {"candidate_A": "plan_one"}}), encoding="utf-8"
            )
            before_existing = (problem / "final_decision.json").read_bytes()
            before_blind = (blind / "blind_selection.json").read_bytes()
            output = compare(
                existing_results_root=root / "existing",
                blind_results_root=root / "blind",
                private_root=root / "private",
                output_root=root / "comparison",
                comparison_label="toy_comparison",
            )
            self.assertTrue(output.is_file())
            self.assertEqual(before_existing, (problem / "final_decision.json").read_bytes())
            self.assertEqual(before_blind, (blind / "blind_selection.json").read_bytes())

    def test_selected_error_rank_report_is_read_only_and_ascending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            problem = self._make_problem(root)
            label = "toy_rank"
            blind = root / "blind" / "execution_metadata_baseline" / label / "main" / "toy_problem"
            blind.mkdir(parents=True)
            (blind / "blind_selection.json").write_text(
                json.dumps(
                    {
                        "problem_id": "toy_problem",
                        "selected_candidate_id": "candidate_A",
                        "abstain": False,
                        "mode": "execution_metadata_baseline",
                        "experiment_label": label,
                        "candidate_pool_scope": "main",
                    }
                ),
                encoding="utf-8",
            )
            private = root / "private" / "execution_metadata_baseline" / label / "main" / "alias_maps"
            private.mkdir(parents=True)
            (private / "toy_problem.json").write_text(
                json.dumps({"alias_to_original_candidate_id": {"candidate_A": "plan_one"}}), encoding="utf-8"
            )
            before_existing = (problem / "evaluated_plans.json").read_bytes()
            before_blind = (blind / "blind_selection.json").read_bytes()
            output = report(
                existing_results_root=root / "existing",
                blind_results_root=root / "blind",
                private_root=root / "private",
                output_root=root / "comparison",
                report_label="toy_rank_report",
            )
            with output.open(newline="", encoding="utf-8") as handle:
                row = next(__import__("csv").DictReader(handle))
            self.assertEqual(row["frozen_error_metric"], "l2_error")
            self.assertEqual(row["blind_selected_error"], "1e-09")
            self.assertEqual(row["error_rank_ascending"], "1")
            self.assertEqual(before_existing, (problem / "evaluated_plans.json").read_bytes())
            self.assertEqual(before_blind, (blind / "blind_selection.json").read_bytes())

    def test_batch_prepare_is_sanitized_and_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            problem = self._make_problem(root)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(build_manifest(Path.cwd())), encoding="utf-8")
            before = (problem / "pde_spec.json").read_bytes()
            job_dir = prepare_batch(
                existing_results_root=root / "existing",
                frozen_manifest=manifest,
                job_root=root / "private" / "batch_jobs",
                experiment_label="toy_batch",
                model="gpt-4.1",
                seed=1,
                timing_root=None,
                timing_experiment=None,
                timing_run_id=None,
                temperature=0.0,
                problem_ids=None,
            )
            request_text = (job_dir / "requests.jsonl").read_text(encoding="utf-8")
            self.assertNotIn("analytic_solution", request_text)
            self.assertNotIn("forbidden", request_text)
            self.assertEqual(before, (problem / "pde_spec.json").read_bytes())

    def test_exactly_one_authoritative_output_path_per_problem(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            selection_path = Path(tmp) / "blind_evaluator_outputs" / "toy_problem" / "blind_selection.json"
            _write_json_exclusive(selection_path, {"problem_id": "toy_problem"})
            with self.assertRaises(FileExistsError):
                _write_json_exclusive(selection_path, {"problem_id": "toy_problem"})
            self.assertEqual(
                [path.name for path in selection_path.parent.glob("blind_selection.json")],
                ["blind_selection.json"],
            )

    def test_solver_replay_measures_solver_call_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code = Path(tmp) / "solver.py"
            code.write_text("def solve_pde(pde_spec, plan):\n    return {'u': [1]}\n", encoding="utf-8")
            result = _replay(code, {"id": "toy", "governing_equation": "u=0"}, {}, timeout_s=5)
            self.assertEqual(result["status"], "success")
            self.assertGreaterEqual(result["solver_execution_seconds"], 0.0)


if __name__ == "__main__":
    unittest.main()
