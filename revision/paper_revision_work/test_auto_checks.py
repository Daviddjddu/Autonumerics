"""Offline tests of auto_checks.py (no API calls).

1. The hand-written layer C, transcribed into the table format, must reproduce the archived hand-written evidence.
2. The validator must reject closed-form solutions and arbitrary code.
The transcriptions below are test fixtures only. They are never shown to the LLM.

  python test_auto_checks.py --main DIR      (DIR: archived main runs)
"""

import argparse
import json
from pathlib import Path

import numpy as np

import auto_checks as auto
import selection_evidence as se
from case_protocol import public_task

EMPTY = dict(periodic_axes=[], region=None, initial={}, boundary=[], curved_boundary=[], residual=[], integrals=[], bounds=[])


def box(axes, value="0"):
    return [dict(field="u", kind="dirichlet", axis=a, side=s, value=value) for a in axes for s in ("min", "max")]


def mean(density, name):
    return dict(name=name, density=density, kind="conserved", rate="0")


R = "sqrt((x-0.5)**2+(y-0.75)**2)"
HAND = {
    "poisson_2d_dirichlet_sin_sin": dict(boundary=box("xy"), residual=[["-dd(u,x)", "-dd(u,y)", "-2*pi**2*sin(pi*x)*sin(pi*y)"]]),
    "helmholtz_2d_dirichlet_sin_sin": dict(boundary=box("xy"), residual=[["-dd(u,x)", "-dd(u,y)", "25*u", "-(2*pi**2+25)*sin(pi*x)*sin(pi*y)"]]),
    "poisson_2d_unit_disk_smooth_manufactured": dict(
        region="x**2+y**2<=1", curved_boundary=[dict(field="u", x="cos(s)", y="sin(s)", value="0")],
        residual=[["-dd(u,x)", "-dd(u,y)", "-16*(x**3-3*x*y**2)"]]),
    "convection_diffusion_1d_boundary_layer_eps1e3": dict(
        boundary=[dict(field="u", kind="dirichlet", axis="x", side="min", value="0"),
                  dict(field="u", kind="dirichlet", axis="x", side="max", value="1")], residual=[["-0.001*dd(u,x)", "d(u,x)"]]),
    "heat_1d_neumann_cosine": dict(
        initial={"u": "cos(pi*x)"}, integrals=[mean("u", "mean_u")], residual=[["dt(u)", "-0.1*dd(u,x)"]],
        boundary=[dict(field="u", kind="neumann", axis="x", side=s, value="0") for s in ("min", "max")]),
    "wave_1d_dirichlet_sine": dict(initial={"u": "sin(pi*x)"}, boundary=box("x"), residual=[["dtt(u)", "-dd(u,x)"]],
                                   bounds=[dict(field="u", min="-1", max="1")]),
    "advection_2d_periodic_sin": dict(
        periodic_axes=["x", "y"], initial={"u": "sin(2*pi*x)*sin(2*pi*y)"}, bounds=[dict(field="u", min="-1", max="1")],
        integrals=[mean("u", "mean_u"), mean("u**2", "mean_square_u")], residual=[["dt(u)", "0.3*d(u,x)", "0.2*d(u,y)"]]),
    "convection_diffusion_2d_periodic_mode": dict(
        periodic_axes=["x", "y"], initial={"u": "sin(2*pi*x)*cos(2*pi*y)"}, bounds=[dict(field="u", min="-1", max="1")],
        integrals=[mean("u", "mean_u")], residual=[["dt(u)", "0.4*d(u,x)", "0.1*d(u,y)", "-0.01*dd(u,x)", "-0.01*dd(u,y)"]]),
    "advection_2d_vortex_reversal": dict(
        periodic_axes=["x", "y"], initial={"u": f"where({R}<=0.15, 0.5*(1+cos(pi*{R}/0.15)), 0)"},
        integrals=[mean("u", "mean_u"), mean("u**2", "mean_square_u")], bounds=[dict(field="u", min="0", max="1")]),
    "burgers_1d_riemann_step_shock": dict(
        initial={"u": "where(x<0,1,0)"}, integrals=[dict(name="integral_u", density="u", kind="conserved", rate="0.5")],
        bounds=[dict(field="u", min="0", max="1")]),
    "porous_medium_1d_barenblatt_m2": dict(
        initial={"u": "maximum(0,0.5-x**2/12)"}, boundary=box("x"), integrals=[mean("u", "integral_u")],
        residual=[["dt(u)", "-dd(u**2,x)"]], bounds=[dict(field="u", min="0", max=None)]),
    "stefan_1d_one_phase_similarity": dict(
        initial={"u": "1-erf(x/(2*sqrt(0.001)))/erf(0.6200626333135955)"}, bounds=[dict(field="u", min="0", max="1")],
        boundary=[dict(field="u", kind="dirichlet", axis="x", side="min", value="1"),
                  dict(field="u", kind="dirichlet", axis="x", side="max", value="0")]),
}


def table_for(problem):
    return {**json.loads(json.dumps(EMPTY)), "fields": ["u"], **HAND[problem]}


def physical(task, path):
    values, axes, end = se._load(task, path)
    if end is not None:
        axes = [axes[0] * end, *axes[1:]]
    return (values if len(task["field_order"]) > 1 else values[None]), axes


def snapshots(task, attempt, run):
    """Archived runs of the same program at T-delta and T-2*delta."""
    found = {}
    for note in attempt.glob("verification/*/verification_of.json"):
        data = json.loads(note.read_text())
        if data["candidate"] == run.name and data["level"].startswith("time_minus"):
            found[data["level"]] = note.parent
    if len(found) < 2:
        return None, None
    delta = .02 * (task["target_time"] - task["initial_time"])
    levels = []
    for step in (1, 2):
        levels.append(physical({**task, "target_time": task["target_time"] - step * delta},
                               found[f"time_minus_{step}delta"] / "solver_output.npz"))
    return levels, delta


def compare(main):
    print(f"{'problem':48s} candidates  largest difference: boundary, residual, integrals, bounds")
    for problem in HAND:
        task, table = public_task(problem), table_for(problem)
        times = (task["initial_time"], task["target_time"]) if task["target_time"] is not None else None
        auto.validate(table, task["axes"], 1, times is not None, task["field_order"])
        worst, count = {k: 0.0 for k in ("boundary", "residual", "integral", "bound")}, 0
        for attempt in sorted(main.glob(f"main__{problem}__multi_full__0[1-4]/attempt_*")):
            stored = attempt / "selection_evidence.json"
            if not stored.is_file():
                continue
            for name, item in json.loads(stored.read_text())["evidence"].items():
                hand = item["numerical_diagnostics"]["available"]
                old = hand.get("public_problem_checks")
                runs = [d for d in attempt.glob(f"{name}_r*_dense_*") if (d / "solver_output.npz").is_file()]
                if old is None or len(runs) != 1:
                    continue
                stack, axes = physical(task, runs[0] / "solver_output.npz")
                earlier, delta = snapshots(task, attempt, runs[0]) if auto.uses_time(table) else (None, None)
                new = auto.evaluate(table, task["axes"], task["bounds"], stack, axes, *(times or (None, None)), earlier, delta)
                count += 1

                def gap(kind, a, b):
                    worst[kind] = max(worst[kind], abs(a - b) / max(abs(a), abs(b), 1e-3))
                a, b = list(old.get("boundary_conditions", {}).values()), list(new.get("boundary_conditions", {}).values())
                assert len(a) == len(b), (problem, old, new)
                for x, y in zip(a, b):
                    gap("boundary", x, y)
                residual = old.get("steady_pde_residual") or hand.get("time_direction_pde_residual") or {}
                if residual.get("status") == "computed" and "pde_residual" in new:
                    gap("residual", residual["term_balanced_relative_residual"],
                        new["pde_residual"]["equation_1"]["term_balanced_relative_residual"])
                volume = 1.0
                if not any(v is None for bound in task["bounds"].values() for v in bound):
                    volume = float(np.prod([v[1] - v[0] for v in task["bounds"].values()]))
                for key, value in old.get("conservation_and_dissipation", {}).items():
                    other = new.get("conservation_and_dissipation", {}).get(key)
                    if other and "public_value_implied_by_initial_data" in value:
                        weight = 1.0 if key.startswith("integral") else volume
                        for p, q in (("public_value_implied_by_initial_data", "value_implied_by_initial_data"),
                                     ("observed_at_output_time", "observed_at_output_time")):
                            gap("integral", value[p] * weight, other[q])
                if "public_solution_bounds" in old:
                    gap("bound", old["public_solution_bounds"]["excursion_over_field_scale"],
                        new["solution_bounds"]["u"]["excursion_over_field_scale"])
        print(f"{problem:48s} {count:5d}      " + "  ".join(f"{v:.1e}" for v in worst.values()))


def rejects():
    good = {**json.loads(json.dumps(EMPTY)), "fields": ["u"], "initial": {"u": "sin(pi*x)"}, "residual": [["dt(u)", "-0.1*dd(u,x)"]]}
    auto.validate(good, ["x"], 1, True)
    bad = {
        "solution as residual": dict(residual=[["u", "-exp(-pi**2*0.1*t)*sin(pi*x)"]]),
        "solution inside a derivative": dict(residual=[["d(u-exp(-t)*sin(pi*x), x)"]]),
        "derivative without field": dict(residual=[["dt(u)", "d(x**2, x)"]]),
        "code": dict(residual=[["__import__('os').getcwd()"]]),
        "attribute": dict(region="x.__class__"),
        "string": dict(region="'a'"),
        "unknown function": dict(initial={"u": "eval(x)"}),
        "extra key": dict(exact="sin(x)"),
        "integral without field": dict(integrals=[dict(name="m", density="sin(x)", kind="conserved", rate="0")]),
        "wrong field count": dict(fields=["u", "v"]),
    }
    for label, change in bad.items():
        try:
            auto.validate({**good, **change}, ["x"], 1, True)
        except (ValueError, SyntaxError):
            continue
        raise AssertionError(f"accepted: {label}")
    print(f"Validator rejects all {len(bad)} forbidden forms.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--main", type=Path, required=True)
    options = parser.parse_args()
    rejects()
    compare(options.main)
