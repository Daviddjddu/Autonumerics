# Direct GPT Term-Balanced Residual Evaluation

This read-only evaluator processes the archived Direct GPT-4.1 and GPT-5.5
Original24 solver outputs that previously reported an ordinary residual.
Solver generation and experiment execution were not repeated, no model API was
called, and the archived Direct GPT artifacts were not modified.

The evaluator uses

`||sum_j T_j(u_h) - f||_L2 / (sum_j ||T_j(u_h)||_L2 + ||f||_L2 + 1e-12)`.

Candidate-returned residual values are not used. Each replay receives only the
saved `solver_visible_pde_spec.json`; the solution-leakage check passed for all
13 eligible execution-success records.

## Aggregate Results

| Model | Problem | Original execution successes | Valid metrics | Median residual |
|---|---|---:|---:|---:|
| GPT-4.1 | Viscous Burgers | 3/3 | 3/3 | 4.704758e-4 |
| GPT-4.1 | Cahn--Hilliard | 3/3 | 3/3 | 9.984615e-1 |
| GPT-4.1 | Gray--Scott | 3/3 | 3/3 | 2.682978e-1 |
| GPT-5.5 | Viscous Burgers | 3/3 | 3/3 | 2.273165e-3 |
| GPT-5.5 | Cahn--Hilliard | 1/3 | 1/1 | 9.671903e-4 |
| GPT-5.5 | Gray--Scott | 0/3 | 0/0 | -- |

## Time-Horizon Adapter

The three GPT-4.1 Gray--Scott solvers hard-code the declared time span
`(0,1)` instead of reading `pde_spec["t_span"]`. The evaluator applies a
temporary AST adapter only when:

1. the assignment targets are recognized time-bound variables;
2. the assigned literals exactly match the frozen PDE specification; and
3. the unadapted solver fails to honor the requested previous-time replay.

The adapter changes the temporary replay source only. It does not modify the
frozen solver file. For all three solvers, the frozen and adapted source
produced array-identical outputs at the original `t=1`. The adapter then
allowed the evaluator to obtain the required `t=0.999` solution rather than
incorrectly setting the temporal derivative to zero.

The valid GPT-4.1 Gray--Scott residuals are `0.2682977539`,
`0.2682977539`, and `0.01707300347`; their median is `0.2682977539`.
