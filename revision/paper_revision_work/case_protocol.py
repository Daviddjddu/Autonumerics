"""Public problem statements and private reference checks for the revision panel."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import erf, jv


ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "AutoNumerics_V1/release/benchmarks/benchmark_200_v1.json"
PUBLIC = {
    "laplace_2d_dirichlet_harmonic": "Solve Δu=0 on [0,1]×[0,1]. Use u(x,0)=u(0,y)=u(1,y)=0 and u(x,1)=sin(pi*x).",
    "helmholtz_2d_annulus_high_frequency": "Solve -Δu-900*u=0 on 0.5<r<1. On r=0.5 prescribe -0.19401825782012266*cos(3*theta), and on r=1 prescribe 0.129211228759725*cos(3*theta). Return the field on Cartesian x,y axes covering [-1,1]^2. Values outside the annulus are ignored by the evaluator.",
    "poisson_2d_dirichlet_sin_sin": "Solve -Δu=2*pi**2*sin(pi*x)*sin(pi*y) on [0,1]×[0,1], with homogeneous Dirichlet boundary conditions.",
    "poisson_2d_unit_disk_smooth_manufactured": "Solve -Δu=16*(x**3-3*x*y**2) on the unit disk, with u=0 on x**2+y**2=1. Return the field on Cartesian x,y axes covering [-1,1]^2. Values outside the disk are ignored by the evaluator.",
    "helmholtz_2d_dirichlet_sin_sin": "Solve -Δu+25*u=(2*pi**2+25)*sin(pi*x)*sin(pi*y) on [0,1]×[0,1], with homogeneous Dirichlet boundary conditions.",
    "porous_medium_1d_barenblatt_m2": "Solve u_t=(u**2)_xx on [-4,4], t in [1,3]. Use u(-4,t)=u(4,t)=0 and u(x,1)=max(0,0.5-x**2/12).",
    "stefan_1d_one_phase_similarity": "Solve u_t=u_xx on 0<x<s(t), t in [0.001,1]. Use u(0,t)=1, u(s(t),t)=0, and s'(t)=-u_x(s(t),t). Let a=0.6200626333135955, t0=0.001. The initial interface is s(t0)=2*a*sqrt(t0), and u(x,t0)=1-erf(x/(2*sqrt(t0)))/erf(a) on the initial interval. At output time return the temperature on a physical x-axis covering [0,s(t)] and include coords['s'] as a one-element axis with the interface position.",
}
BOUNDS_AND_TIMES = {
    "laplace_2d_dirichlet_harmonic": (((0, 1), (0, 1)), None),
    "reaction_diffusion_2d_linear_dirichlet": (((0, 1), (0, 1)), (0, .2)),
    "euler_1d_linear_acoustics": (((0, 2*np.pi),), (0, 2)),
    "helmholtz_2d_annulus_high_frequency": (((-1, 1), (-1, 1)), None),
    "poisson_2d_dirichlet_sin_sin": (((0, 1), (0, 1)), None),
    "poisson_2d_unit_disk_smooth_manufactured": (((-1, 1), (-1, 1)), None),
    "heat_1d_neumann_cosine": (((0, 1),), (0, .2)),
    "convection_diffusion_1d_boundary_layer_eps1e3": (((0, 1),), None),
    "wave_1d_dirichlet_sine": (((0, 1),), (0, 5)),
    "advection_2d_vortex_reversal": (((0, 1), (0, 1)), (0, 8)),
    "convection_diffusion_2d_periodic_mode": (((0, 1), (0, 1)), (0, .5)),
    "burgers_1d_riemann_step_shock": (((-1, 1),), (0, .6)),
    "advection_2d_periodic_sin": (((0, 1), (0, 1)), (0, .5)),
    "porous_medium_1d_barenblatt_m2": (((-4, 4),), (1, 3)),
    "helmholtz_2d_dirichlet_sin_sin": (((0, 1), (0, 1)), None),
    "stefan_1d_one_phase_similarity": (((0, None),), (.001, 1)),
}


@lru_cache(maxsize=1)
def catalog():
    return {item["id"]: item for item in json.loads(CATALOG.read_text())}


def public_task(problem):
    if problem not in BOUNDS_AND_TIMES:
        raise KeyError(f"No reviewed public specification for {problem}")
    bounds, times = BOUNDS_AND_TIMES[problem]
    description = PUBLIC.get(problem)
    if description is None:
        lines = catalog()[problem]["description"].splitlines()
        stop = next((i for i, line in enumerate(lines) if line.strip().startswith(
            ("Analytic solution", "Exact solution", "Because the velocity reverses", "The entropy solution"))), len(lines))
        description = "\n".join(lines[:stop]).strip()
    names = list("xy"[:len(bounds)])
    periodic = "periodic" in description.lower()
    target = (times[0] + (times[1] - times[0]) / 2
              if problem == "advection_2d_vortex_reversal" else times[1] if times else None)
    if target is not None and target != times[1]:
        description += f"\nThe requested evaluation output is at t={target:g}, with the original velocity coefficient."
    return {"description": description, "axes": names, "bounds": {name: list(bound) for name, bound in zip(names, bounds)},
            "periodic": periodic, "initial_time": times[0] if times else None, "target_time": target,
            "field_order": ["p", "u"] if problem == "euler_1d_linear_acoustics" else ["u"]}


def _vortex(x, y, time):
    def velocity(t, flat):
        a, b = flat.reshape(2, -1)
        factor = np.cos(np.pi*t/8)
        return np.r_[np.sin(np.pi*a)**2*np.sin(2*np.pi*b)*factor,
                     -np.sin(np.pi*b)**2*np.sin(2*np.pi*a)*factor]

    if time in (0, 8):
        a, b = x, y
    else:
        solution = solve_ivp(velocity, (time, 0), np.r_[x.ravel(), y.ravel()],
                             method="DOP853", rtol=1e-9, atol=1e-11, t_eval=[0])
        if not solution.success:
            raise RuntimeError("Characteristic integration failed")
        a, b = (solution.y[:, -1].reshape((2, *x.shape))) % 1
    radius = np.hypot(a-.5, b-.75)
    return np.where(radius <= .15, .5*(1+np.cos(np.pi*radius/.15)), 0)


def reference(problem, axes, time):
    x = axes[0]
    y = axes[1] if len(axes) > 1 else None
    p = np.pi
    radius = np.hypot(x, y) if y is not None else None
    if problem in {"poisson_2d_dirichlet_sin_sin", "helmholtz_2d_dirichlet_sin_sin"}:
        return np.sin(p*x)*np.sin(p*y), None
    if problem == "laplace_2d_dirichlet_harmonic":
        return np.sinh(p*y)*np.sin(p*x)/np.sinh(p), None
    if problem == "reaction_diffusion_2d_linear_dirichlet":
        return np.exp((1-.1*p*p)*time)*np.sin(p*x)*np.sin(p*y), None
    if problem == "euler_1d_linear_acoustics":
        return np.array([np.sin(x)*np.cos(time), -np.cos(x)*np.sin(time)]), None
    if problem == "helmholtz_2d_annulus_high_frequency":
        return jv(3, 30*radius)*np.cos(3*np.arctan2(y, x)), (radius > .5) & (radius < 1)
    if problem == "poisson_2d_unit_disk_smooth_manufactured":
        return (1-radius**2)*(x**3-3*x*y**2), radius <= 1
    if problem == "heat_1d_neumann_cosine":
        return np.exp(-.1*p*p*time)*np.cos(p*x), None
    if problem == "convection_diffusion_1d_boundary_layer_eps1e3":
        return np.exp((x-1)*1000), None
    if problem == "wave_1d_dirichlet_sine":
        return np.cos(p*time)*np.sin(p*x), None
    if problem == "advection_2d_vortex_reversal":
        return _vortex(x, y, time), None
    if problem == "convection_diffusion_2d_periodic_mode":
        return np.exp(-.02*(2*p)**2*time)*np.sin(2*p*(x-.4*time))*np.cos(2*p*(y-.1*time)), None
    if problem == "burgers_1d_riemann_step_shock":
        return (x < time/2).astype(float), None
    if problem == "advection_2d_periodic_sin":
        return np.sin(2*p*(x-.3*time))*np.sin(2*p*(y-.2*time)), None
    if problem == "porous_medium_1d_barenblatt_m2":
        return time**(-1/3)*np.maximum(0, .5-x*x/(12*time**(2/3))), None
    if problem == "stefan_1d_one_phase_similarity":
        level = .6200626333135955
        return np.maximum(0, 1-erf(x/(2*np.sqrt(time)))/erf(level)), None
    raise KeyError(problem)


def checked_output(task, output_path):
    """Public, reference-free output checks shared by the sandbox and the private scorer."""
    with np.load(output_path, allow_pickle=False) as output:
        values = np.asarray(output["u"])
        missing = [axis for axis in task["axes"] if f"coord_{axis}" not in output]
        if missing:
            raise ValueError(f"coords must contain 1-D arrays for axes {task['axes']}; missing {missing}")
        axes = [np.asarray(output[f"coord_{axis}"], dtype=float).ravel() for axis in task["axes"]]
        # A right bound of None marks a moving boundary; its position is returned as coords['s'].
        moving = any(bound[1] is None for bound in task["bounds"].values())
        end = (float(output["coord_s"][0]) if "coord_s" in output else float(axes[0][-1])) if moving else None
    shape = tuple(len(axis) for axis in axes)
    expected = (len(task["field_order"]), *shape) if len(task["field_order"]) > 1 else shape
    if len(task["field_order"]) == 1 and values.shape == (1, *shape):
        values = values[0]  # Unambiguous single-field stack.
    if values.shape != expected:
        raise ValueError(f"Expected field shape {expected} (fields {task['field_order']}, axes {task['axes']} "
                         f"with ij indexing), received {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError("Field contains NaN or Inf")
    weights = np.ones(shape)
    for i, (name, axis) in enumerate(zip(task["axes"], axes)):
        left, right = task["bounds"][name]
        right = end if right is None else right
        diffs = np.diff(axis)
        if len(axis) < 9 or np.min(diffs) <= 0 or right <= left:
            raise ValueError(f"Insufficient or invalid {name}-axis")
        tolerance = 1.1 * max(diffs) if task["periodic"] else 1e-7*(right-left)
        if abs(axis[0]-left) > tolerance or abs(axis[-1]-right) > tolerance:
            raise ValueError(f"{name}-axis does not cover the requested physical domain")
        sample_weights = np.r_[diffs[0]/2, (diffs[:-1]+diffs[1:])/2, diffs[-1]/2]
        if task["periodic"]:
            wrap = (right-left) - (axis[-1]-axis[0])
            sample_weights[[0, -1]] += max(0, wrap)/2
        weights *= sample_weights.reshape(tuple(len(axis) if j == i else 1 for j in range(len(axes))))
    return values, axes, shape, weights, end


def score(problem, output_path):
    task = public_task(problem)
    values, axes, shape, weights, end = checked_output(task, output_path)
    moving = problem == "stefan_1d_one_phase_similarity"
    exact, mask = reference(problem, np.meshgrid(*axes, indexing="ij"), task["target_time"] or 0)
    if mask is not None:
        weights *= mask
    norm = np.sum(weights*np.abs(exact)**2)
    if not np.isfinite(norm) or norm <= 1e-20:
        raise ValueError("Reference norm on returned grid is zero or undefined")
    error = float(np.sqrt(np.sum(weights*np.abs(values-exact)**2)/norm))
    interface_error = (abs(end/(2*.6200626333135955*np.sqrt(task["target_time"]))-1) if moving else None)
    return {"relative_l2": error, "relative_interface_error": interface_error,
            "threshold": .01, "passed": error <= .01 and (interface_error is None or interface_error <= .01),
            "grid_shape": list(shape), "target_time": task["target_time"]}
