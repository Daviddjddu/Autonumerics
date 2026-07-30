import unittest

import numpy as np

import recompute_term_balanced_residuals as term_residual
from residual_metrics import compute_evaluator_residual_metrics


class TermBalancedResidualTests(unittest.TestCase):
    def test_balanced_metric_uses_sum_of_term_norms(self):
        terms = {
            "left": np.array([1.0, 2.0]),
            "right": np.array([-1.0, -2.0]),
        }
        metric = term_residual._balanced_metric(
            terms["left"] + terms["right"],
            terms,
            1.0,
        )
        self.assertEqual(metric["term_balanced_relative_residual"], 0.0)
        self.assertGreater(metric["normalization_denominator"], 0.0)
        self.assertEqual(metric["normalization_epsilon"], 1.0e-12)

    def test_solver_reported_residual_is_not_an_evaluator_argument(self):
        accepted = term_residual._uses_ordinary_solver_residual(
            "burgers_1d_viscous_periodic",
            {
                "error": None,
                "metrics": {
                    "l2_error": None,
                    "relative_residual": 1.0e-9,
                },
            },
        )
        self.assertTrue(accepted)

    def test_explicit_l2_candidate_is_excluded(self):
        accepted = term_residual._uses_ordinary_solver_residual(
            "burgers_1d_viscous_periodic",
            {
                "error": None,
                "metrics": {
                    "l2_error": 0.1,
                    "relative_residual": 1.0e-9,
                },
            },
        )
        self.assertFalse(accepted)

    def test_implicit_problem_is_excluded(self):
        accepted = term_residual._uses_ordinary_solver_residual(
            "burgers_inviscid_1d_periodic_implicit",
            {
                "error": None,
                "metrics": {
                    "l2_error": None,
                    "relative_residual": 1.0e-9,
                },
            },
        )
        self.assertFalse(accepted)

    def test_runtime_adapter_sanitizes_analytic_solution(self):
        solver_source = """
import numpy as np

def solve_pde(pde_spec, plan):
    if "analytic_solution" in pde_spec:
        raise RuntimeError("solution leakage")
    x = np.linspace(0.0, 1.0, 5)
    y = np.linspace(0.0, 1.0, 5)
    u = np.zeros((5, 5))
    return {
        "u": u,
        "coords": {"x": x, "y": y},
        "t": np.array([0.0]),
        "residual": np.zeros_like(u),
    }
"""
        result = term_residual.evaluate_solver_source(
            problem_id="codepde_darcy_2d_dirichlet_zero_rhs1_batch_coeff",
            pde_spec={
                "id": "codepde_darcy_2d_dirichlet_zero_rhs1_batch_coeff",
                "time_dependent": False,
                "parameters": {"a(x,y)": "1.0 + 0.0*x"},
                "analytic_solution": {"expression": "secret"},
            },
            plan={"plan_id": "test"},
            solver_source=solver_source,
            timeout_s=5,
        )
        self.assertEqual(result["status"], "success")
        self.assertAlmostEqual(result["term_balanced_relative_residual"], 1.0)

    def test_unsupported_problem_does_not_promote_legacy_residual(self):
        metrics, note = compute_evaluator_residual_metrics(
            pde_spec={"id": "unsupported_problem"},
            result={
                "u": np.ones(4),
                "coords": {"x": np.linspace(0.0, 1.0, 4)},
                "residual": np.zeros(4),
            },
            plan={"plan_id": "test"},
            solver_source="def solve_pde(pde_spec, plan): return {}",
            timeout_s=5,
        )
        self.assertEqual(metrics["residual_metric_status"], "unsupported_problem")
        self.assertIsNone(metrics["relative_residual"])
        self.assertEqual(metrics["legacy_solution_normalized_residual"], 0.0)
        self.assertIn("unsupported_problem", note)

    def test_scalar_solver_residual_is_legacy_only(self):
        metrics, _ = compute_evaluator_residual_metrics(
            pde_spec={"id": "unsupported_problem"},
            result={"u": np.ones(4), "residual": 1.0e-9},
            plan=None,
            solver_source=None,
            timeout_s=5,
        )
        self.assertIsNone(metrics["relative_residual"])
        self.assertEqual(metrics["legacy_solution_normalized_residual"], 1.0e-9)
        self.assertFalse(metrics["candidate_returned_residual_used"])


if __name__ == "__main__":
    unittest.main()
