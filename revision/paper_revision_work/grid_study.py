"""Replay the archived V1 solvers at controlled grid spacings and time steps."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np


WORK = Path(__file__).resolve().parent
RELEASE = WORK.parent / "AutoNumerics_V1/release"
ARCHIVE = RELEASE / "results/paper_result_0711/original24_main_pipeline"
V1_PATHS = [str(RELEASE / "implementation" / name) for name in
            ("residual_evaluation", "main_pipeline")]
sys.path[:0] = V1_PATHS
os.environ["PYTHONPATH"] = os.pathsep.join(V1_PATHS + [os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)
from recompute_term_balanced_residuals import _replay  # noqa: E402


CASES = {
    "poisson_2d_dirichlet_sin_sin": ("plan_fd_2nd_order_uniform_50x50", (9, 17, 33, 65)),
    "heat_1d_neumann_cosine": ("plan_plan_fd_crank_nicolson_mediumres", (17, 33, 65, 129)),
    "wave_1d_dirichlet_sine": ("plan_plan_fd_2ndorder_leapfrog", (17, 33, 65, 129)),
}


def read_json(path):
    return json.loads(path.read_text())


def relative_l2(values, reference, axes):
    def integral(array):
        for axis in reversed(axes):
            array = np.trapezoid(array, x=axis, axis=-1)
        return float(np.sum(array))

    return float(np.sqrt(integral((values - reference) ** 2) / integral(reference ** 2)))


def fourth_derivative(values, spacing, axis):
    samples = np.moveaxis(values, axis, 0)
    result = (-samples[:-4] + 16*samples[1:-3] - 30*samples[2:-2]
              + 16*samples[3:-1] - samples[4:]) / (12 * spacing**2)
    return np.moveaxis(result, 0, axis)


def balanced_residual(left, right):
    return float(np.linalg.norm(left - right) /
                 max(np.linalg.norm(left) + np.linalg.norm(right), 1e-12))


def run_case(problem_id, plan_id, sizes):
    folder = ARCHIVE / problem_id / "code" / plan_id
    archive_run, = sorted(folder.glob("saved_solver_Dense_*_run.py"))
    prefix = archive_run.name.removesuffix("_run.py")
    spec = read_json(folder / f"{prefix}_pde_spec.json")
    plan = read_json(folder / f"{prefix}_plan.json")
    digest = hashlib.sha256(archive_run.read_bytes()).hexdigest()
    final_time = spec.get("final_time")
    is_heat = problem_id.startswith("heat")
    rows = []

    for points in sizes:
        h = 1 / (points - 1)
        nominal_dt = 0.002 if is_heat else 0.8 * h
        spatial = {**plan["spatial_discretization"], "Nx": points}
        if final_time is None:
            spatial["Ny"] = points

        def replay(target_time=None, dt=None):
            current_spec = dict(spec)
            current_plan = {**plan, "spatial_discretization": spatial}
            fields = ()
            if target_time is not None:
                current_spec.update(t_span=[0.0, target_time], final_time=target_time)
                current_plan["time_stepping"] = {
                    **plan["time_stepping"], "dt": dt * (1 + 8*np.finfo(float).eps),
                    "t_final": target_time,
                }
                fields = ("u0", "dt", "Nt") if is_heat else ("u0", "v0", "dt", "Nt")
            status, output = _replay(archive_run, current_spec, current_plan,
                                     timeout_s=90, capture_fields=fields)
            if status["status"] != "success":
                raise RuntimeError(f"{problem_id}, N={points}, t={target_time}: {status}")
            if not np.all(np.isfinite(output["u"])):
                raise ValueError(f"Non-finite field for {problem_id}, N={points}")
            return output, status["solver_execution_seconds"]

        dt_requested = None
        if final_time is not None:
            steps = int(np.ceil(final_time / nominal_dt))
            steps += -steps % 4
            dt_requested = final_time / steps
        output, elapsed = replay(final_time, dt_requested)
        field = output["u"]
        axes = tuple(output[f"coord__{name}"] for name in ("x", "y")
                     if f"coord__{name}" in output)
        if field.shape != (points,) * len(axes) or not all(np.allclose(np.diff(a), h) for a in axes):
            raise ValueError(f"Unexpected realized grid for {problem_id}, N={points}")
        row = dict(problem_id=problem_id, plan_id=plan_id, code_sha256=digest,
                   grid_points=points, h=h, solver_seconds=elapsed)
        if final_time is None:
            x, y = np.meshgrid(*axes, indexing="ij")
            exact = np.sin(np.pi*x) * np.sin(np.pi*y)
            second_x = fourth_derivative(field, h, 0)[:, 2:-2]
            second_y = fourth_derivative(field, h, 1)[2:-2, :]
            row.update(boundary_max=float(np.max(np.abs(np.r_[field[[0, -1], :].ravel(),
                                                               field[:, [0, -1]].ravel()]))),
                       independent_residual=balanced_residual(
                           -second_x-second_y, (2*np.pi**2*exact)[2:-2, 2:-2]))
        else:
            dt = float(output["dt"])
            nt = int(output["Nt"])
            if not np.isclose(output["t"][-1], final_time) or nt != steps:
                raise ValueError(f"Unexpected realized time grid for {problem_id}, N={points}")
            x, = axes
            middle = final_time / 2 if is_heat else final_time / 4
            previous, _ = replay(middle - dt, dt)
            central, _ = replay(middle, dt)
            following, _ = replay(middle + dt, dt)
            earlier, _ = replay(final_time - dt, dt)
            for snapshot in (previous, central, following, earlier):
                if not np.isclose(float(snapshot["dt"]), dt, rtol=1e-10, atol=0):
                    raise ValueError("Diagnostic time samples used different solver time steps")
            middle_field = central["u"]
            laplacian = fourth_derivative(middle_field, h, 0)
            row.update(dt=dt, steps=nt, diagnostic_time=middle)
            if is_heat:
                initial = np.cos(np.pi*x)
                exact = np.exp(-0.1*np.pi**2*final_time) * initial
                middle_exact = np.exp(-0.1*np.pi**2*middle) * initial
                derivative = (following["u"] - previous["u"]) / (2*dt)
                boundary = np.array([-3*field[0]+4*field[1]-field[2],
                                     3*field[-1]-4*field[-2]+field[-3]]) / (2*h)
                row.update(boundary_max=float(np.max(np.abs(boundary))),
                           mass_absolute_drift=float(abs(np.trapezoid(field-output["u0"], x=x))),
                           independent_residual=balanced_residual(derivative[2:-2], 0.1*laplacian))
            else:
                initial = np.sin(np.pi*x)
                exact = np.cos(np.pi*final_time) * initial
                middle_exact = np.cos(np.pi*middle) * initial
                second_time = (following["u"] - 2*middle_field + previous["u"]) / dt**2
                velocity = (field - earlier["u"]) / dt
                gradient = np.diff((field + earlier["u"]) / 2) / h
                energy = 0.5*(np.trapezoid(velocity**2, x=x) + h*np.sum(gradient**2))
                row.update(boundary_max=float(np.max(np.abs(field[[0, -1]]))),
                           initial_velocity_max=float(np.max(np.abs(output["v0"]))),
                           energy_relative_drift=float(abs(energy/(np.pi**2/4) - 1)),
                           independent_residual=balanced_residual(second_time[2:-2], laplacian))
            row.update(initial_displacement_l2=relative_l2(output["u0"], initial, axes),
                       diagnostic_error_over_initial_norm=relative_l2(
                           middle_field - middle_exact + initial, initial, axes))
        row["relative_l2"] = relative_l2(field, exact, axes)
        if rows:
            row["observed_order"] = float(np.log(rows[-1]["relative_l2"] / row["relative_l2"])
                                          / np.log(rows[-1]["h"] / h))
            if "diagnostic_error_over_initial_norm" in row:
                row["diagnostic_observed_order"] = float(np.log(rows[-1]["diagnostic_error_over_initial_norm"] /
                    row["diagnostic_error_over_initial_norm"]) / np.log(rows[-1]["h"] / h))
        rows.append(row)
        print(f"{problem_id}: N={points}, relative L2={row['relative_l2']:.6g}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORK / "tables/v1_grid_refinement.csv")
    args = parser.parse_args()
    rows = [row for problem, (plan, points) in CASES.items() for row in run_case(problem, plan, points)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(args.output)


if __name__ == "__main__":
    main()
