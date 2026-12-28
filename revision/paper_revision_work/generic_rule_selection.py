"""Post hoc: how far do the generic evidence layers get without the problem-specific layer C? No API calls.

Layer A (agreement between candidates) and layer B (self-convergence) need no per-problem code; layer C (boundary,
residual and conservation checks) is written per problem. On every multi-agent and one-shot pool of the controlled
study that contains at least one passing candidate, simple deterministic rules pick the candidate with the best
value of one evidence type and are compared with the actual selector (LLM over layers A+B+C).

Reads tables/post_run/candidates.csv; writes tables/post_run/generic_rule_selection.json.
"""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

WORK = Path(__file__).resolve().parent


def value(row, key):
    return float(row[key]) if row[key] not in ("", None) else math.inf


def residual(row):
    time_residual = value(row, "time_residual")
    return time_residual if time_residual < math.inf else value(row, "steady_residual")


RULES = {
    "agreement (A)": lambda r: value(r, "agreement_median"),
    "self-convergence (B)": lambda r: value(r, "self_conv_diff"),
    "agreement then self-convergence (A, B; generic only)": lambda r: (value(r, "agreement_median"),
                                                                      value(r, "self_conv_diff")),
    "residual (C, problem-specific)": residual,
}


def main():
    pools = defaultdict(list)
    for row in csv.DictReader(open(WORK / "tables/post_run/candidates.csv")):
        if row["condition"] in ("multi_full", "one_shot_bok"):
            pools[(row["condition"], row["job_id"])].append(row)
    result = {}
    for condition in ("multi_full", "one_shot_bok"):
        eligible = [rows for (c, _), rows in pools.items()
                    if c == condition and any(r["pass"] == "True" for r in rows)]
        line = {"pools_with_passing_candidate": len(eligible)}
        for name, key in RULES.items():
            line[name] = sum(min(rows, key=key)["pass"] == "True" for rows in eligible)
        line["actual selector (LLM over A+B+C)"] = sum(
            any(r["selected"] == "True" and r["pass"] == "True" for r in rows) for rows in eligible)
        result[condition] = line
    (WORK / "tables/post_run/generic_rule_selection.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
