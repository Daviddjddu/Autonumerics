import unittest

from pde_spec_sanitizer import strip_evaluator_only_solution_data
from plan_evaluator import evaluate_plan
from plan_selector_v2 import _compact_evaluated_plans


class ResidualPipelineContractTests(unittest.TestCase):
    def test_solver_side_sanitizer_removes_nested_solution_data(self):
        safe = strip_evaluator_only_solution_data(
            {
                "description": (
                    "Solve u_t = u_xx on t in [0, 1].\n"
                    "Exact solution: exp(-t) sin(x).\n"
                    "Initial condition: u(x, 0) = sin(x)."
                ),
                "analytic_solution": {"expression": "exp(-t) * sin(x)"},
                "metadata": {
                    "exact_solution_present": True,
                    "forcing": "0",
                },
                "t_span": [0.0, 1.0],
            }
        )
        self.assertNotIn("analytic_solution", safe)
        self.assertNotIn("exact_solution_present", safe["metadata"])
        self.assertNotIn("Exact solution", safe["description"])
        self.assertIn("Initial condition", safe["description"])
        self.assertEqual(safe["metadata"]["forcing"], "0")
        self.assertEqual(safe["t_span"], [0.0, 1.0])

    def test_plan_evaluator_does_not_read_solution_only_description(self):
        base = {
            "id": "heat_test",
            "family": "heat",
            "dimension": 1,
            "order": 2,
            "time_dependent": True,
            "domain": {"bounds": {"x": [0.0, 1.0]}},
            "boundary_conditions": {"type": "periodic"},
            "description": "Solve the heat equation.",
        }
        leaked = {
            **base,
            "description": (
                "Solve the heat equation.\n"
                "Exact solution: exp(-t) sin(2 pi x)."
            ),
            "analytic_solution": {"expression": "exp(-t) * sin(2*pi*x)"},
        }
        plan = {
            "plan_id": "plan_1",
            "description": "Finite difference Crank-Nicolson",
            "spatial_discretization": {"scheme": "finite_difference", "Nx": 64},
            "time_stepping": {
                "method": "Crank-Nicolson",
                "explicit_or_implicit": "implicit",
                "dt": 0.01,
                "Nt": 100,
            },
        }
        self.assertEqual(evaluate_plan(base, plan), evaluate_plan(leaked, plan))

    def test_selector_receives_authoritative_metric_not_legacy_diagnostic(self):
        compact = _compact_evaluated_plans(
            [
                {
                    "plan_id": "plan_1",
                    "metrics": {
                        "relative_residual": 0.1,
                        "term_balanced_relative_residual": 0.1,
                        "residual_metric_name": "evaluator_term_balanced_relative_residual",
                        "residual_metric_status": "success",
                        "legacy_solution_normalized_residual": 1.0e-12,
                        "residual_metric_diagnostic": {"secret": "large replay payload"},
                    },
                }
            ]
        )
        metrics = compact[0]["metrics"]
        self.assertEqual(metrics["relative_residual"], 0.1)
        self.assertEqual(metrics["term_balanced_relative_residual"], 0.1)
        self.assertNotIn("legacy_solution_normalized_residual", metrics)
        self.assertNotIn("residual_metric_diagnostic", metrics)


if __name__ == "__main__":
    unittest.main()
