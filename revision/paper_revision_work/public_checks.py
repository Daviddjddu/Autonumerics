"""Reference-free checks derived only from each problem's public statement.

Every quantity here is transcribed from the public description returned by case_protocol.public_task:
boundary data, initial data, PDE coefficients, and conservation laws that follow from them. Nothing reads
the private evaluator. Checks report raw, normalized numbers without pass/fail thresholds; the blind
selector interprets them. Problems without an entry get no problem-specific checks (status "unsupported").
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator


PI = np.pi


def _fine_integral_1d(function, left, right, n=20001):
    x = np.linspace(left, right, n)
    return float(np.trapezoid(function(x), x))


def _fine_integral_2d(function, n=801):
    x = np.linspace(0, 1, n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    values = function(X, Y)
    return float(np.trapezoid(np.trapezoid(values, x, axis=1), x)), float(
        np.trapezoid(np.trapezoid(values**2, x, axis=1), x))


def _bell(X, Y):
    r = np.sqrt((X-.5)**2 + (Y-.75)**2)
    return np.where(r <= .15, .5*(1+np.cos(PI*r/.15)), 0.0)


_BELL_MASS, _BELL_SQUARE = _fine_integral_2d(_bell)

# Region masks for problems posed on non-rectangular domains (public: "Values outside ... are ignored").
REGIONS = {
    "poisson_2d_unit_disk_smooth_manufactured": lambda X, Y: X**2 + Y**2 <= 1,
    "helmholtz_2d_annulus_high_frequency": lambda X, Y: (X**2 + Y**2 >= .25) & (X**2 + Y**2 <= 1),
}

zero = lambda *coords: 0.0  # noqa: E731

# Each entry: dirichlet/neumann on box sides (axis, side 0|1, value function of the other coordinate),
# circles (radius, function of theta) for curved Dirichlet data, steady residual terms, invariants and
# public bounds. Invariant targets are computed from the public initial data.
CHECKS = {
    "laplace_2d_dirichlet_harmonic": dict(
        dirichlet=[("x", 0, zero), ("x", 1, zero), ("y", 0, zero), ("y", 1, lambda x: np.sin(PI*x))],
        residual=lambda u, d: [d["dxx"](u), d["dyy"](u)]),
    "poisson_2d_dirichlet_sin_sin": dict(
        dirichlet=[("x", 0, zero), ("x", 1, zero), ("y", 0, zero), ("y", 1, zero)],
        residual=lambda u, d: [-d["dxx"](u), -d["dyy"](u), -2*PI**2*np.sin(PI*d["X"])*np.sin(PI*d["Y"])]),
    "helmholtz_2d_dirichlet_sin_sin": dict(
        dirichlet=[("x", 0, zero), ("x", 1, zero), ("y", 0, zero), ("y", 1, zero)],
        residual=lambda u, d: [-d["dxx"](u), -d["dyy"](u), 25*d["c"](u),
                                -(2*PI**2+25)*np.sin(PI*d["X"])*np.sin(PI*d["Y"])]),
    "poisson_2d_unit_disk_smooth_manufactured": dict(
        circles=[(1.0, lambda theta: 0*theta)],
        residual=lambda u, d: [-d["dxx"](u), -d["dyy"](u), -16*(d["X"]**3-3*d["X"]*d["Y"]**2)]),
    "helmholtz_2d_annulus_high_frequency": dict(
        circles=[(.5, lambda theta: -0.19401825782012266*np.cos(3*theta)),
                 (1.0, lambda theta: 0.129211228759725*np.cos(3*theta))],
        residual=lambda u, d: [-d["dxx"](u), -d["dyy"](u), -900*d["c"](u)]),
    "convection_diffusion_1d_boundary_layer_eps1e3": dict(
        dirichlet=[("x", 0, zero), ("x", 1, lambda: 1.0)],
        residual=lambda u, d: [-1e-3*d["dxx"](u), d["dx"](u)]),
    "heat_1d_neumann_cosine": dict(
        neumann=[("x", 0), ("x", 1)],
        invariants={"mean_u": 0.0}),  # d/dt of the mean vanishes under homogeneous Neumann data; mean of cos(pi x) is 0.
    "reaction_diffusion_2d_linear_dirichlet": dict(
        dirichlet=[("x", 0, zero), ("x", 1, zero), ("y", 0, zero), ("y", 1, zero)]),
    "wave_1d_dirichlet_sine": dict(
        dirichlet=[("x", 0, zero), ("x", 1, zero)],
        bounds=(-1.0, 1.0)),  # Odd-periodic d'Alembert solution never exceeds max|u0| for zero initial velocity.
    "euler_1d_linear_acoustics": dict(
        invariants={"mean_p": 0.0, "mean_u": 0.0, "acoustic_energy": PI/2}),  # integral of (p^2+u^2)/2, rho0=c=1.
    "advection_2d_periodic_sin": dict(
        invariants={"mean_u": 0.0, "mean_square_u": .25}, bounds=(-1.0, 1.0)),
    "convection_diffusion_2d_periodic_mode": dict(
        invariants={"mean_u": 0.0}, upper_mean_square=.25, bounds=(-1.0, 1.0)),
    "advection_2d_vortex_reversal": dict(
        invariants={"mean_u": _BELL_MASS, "mean_square_u": _BELL_SQUARE}, bounds=(0.0, 1.0)),
    "burgers_1d_riemann_step_shock": dict(
        invariants={"integral_u": 1.0 + .5*.6}, bounds=(0.0, 1.0)),  # inflow flux u^2/2 = 1/2 at x=-1 for t<=0.6.
    "porous_medium_1d_barenblatt_m2": dict(
        dirichlet=[("x", 0, zero), ("x", 1, zero)],
        invariants={"integral_u": _fine_integral_1d(lambda x: np.maximum(0, .5-x**2/12), -4, 4)},
        bounds=(0.0, None)),
    "stefan_1d_one_phase_similarity": dict(
        dirichlet=[("x", 0, lambda: 1.0), ("x", 1, zero)], bounds=(0.0, 1.0),
        min_interface=2*0.6200626333135955*np.sqrt(.001)),
}


def _edge_value(values, axis_index, axis, side, bound):
    """Field on one box side, extrapolated linearly when the grid does not contain the boundary node."""
    first, second = (0, 1) if side == 0 else (-1, -2)
    u0 = np.take(values, first, axis=axis_index)
    u1 = np.take(values, second, axis=axis_index)
    x0, x1 = axis[first], axis[second]
    return u0 + (u1 - u0) * (bound - x0) / (x1 - x0)


def _edge_derivative(values, axis_index, axis, side):
    first = [0, 1, 2] if side == 0 else [-1, -2, -3]
    u = [np.take(values, index, axis=axis_index) for index in first]
    h = abs(axis[first[1]] - axis[first[0]])
    return (-3*u[0] + 4*u[1] - u[2]) / (2*h) * (1 if side == 0 else -1)


def _norm(values, mask=None):
    values = np.asarray(values, dtype=float)
    if mask is not None:
        values = values[mask]
    return float(np.sqrt(np.mean(values**2))) if values.size else 0.0


def run_public_checks(problem_id, task, values, axes, end=None):
    spec = CHECKS.get(problem_id)
    if spec is None:
        return {"status": "unsupported", "reason": "no public check catalogue for this problem"}
    names = task["axes"]
    fields = task["field_order"]
    field_values = {name: (values[i] if len(fields) > 1 else values) for i, name in enumerate(fields)}
    u = field_values[fields[-1]] if len(fields) == 1 else None
    scale = max(float(np.max(np.abs(values))), 1e-12)
    report = {"status": "computed", "field_scale_max_abs": scale}
    bounds = {name: list(task["bounds"][name]) for name in names}
    if end is not None:
        bounds[names[0]][1] = end

    boundary = {}
    for axis_name, side, function in spec.get("dirichlet", []):
        index = names.index(axis_name)
        edge = _edge_value(u, index, axes[index], side, bounds[axis_name][side])
        others = [axes[j] for j in range(len(axes)) if j != index]
        target = function(*others) if others else function()
        target = np.broadcast_to(np.asarray(target, dtype=float), np.shape(edge))
        boundary[f"dirichlet_{axis_name}{'_min' if side == 0 else '_max'}_max_abs_mismatch_over_field_scale"] = (
            float(np.max(np.abs(edge - target))) / scale)
    for axis_name, side in spec.get("neumann", []):
        index = names.index(axis_name)
        slope = _edge_derivative(u, index, axes[index], side)
        interior_slope = float(np.max(np.abs(np.gradient(u, axes[index], axis=index)))) or 1e-12
        boundary[f"neumann_{axis_name}{'_min' if side == 0 else '_max'}_normal_derivative_over_max_interior_gradient"] = (
            float(np.max(np.abs(slope))) / interior_slope)
    if spec.get("circles"):
        interpolator = RegularGridInterpolator(tuple(axes), u, bounds_error=False, fill_value=None)
        theta = np.linspace(0, 2*PI, 721)[:-1]
        for radius, function in spec["circles"]:
            points = np.column_stack([radius*np.cos(theta), radius*np.sin(theta)])
            mismatch = np.abs(interpolator(points) - function(theta))
            boundary[f"dirichlet_circle_r{radius:g}_max_abs_mismatch_over_field_scale"] = float(np.max(mismatch)) / scale
    if boundary:
        report["boundary_conditions"] = boundary

    if "residual" in spec:
        report["steady_pde_residual"] = _steady_residual(problem_id, spec["residual"], u, axes)

    if "invariants" in spec or "upper_mean_square" in spec:
        weights = _quadrature(axes, task["periodic"])
        length = float(np.prod([bounds[name][1]-bounds[name][0] for name in names]))
        invariants = {}
        for name, target in spec.get("invariants", {}).items():
            if name == "acoustic_energy":
                observed = float(np.sum(weights*(field_values["p"]**2 + field_values["u"]**2))/2)
            elif name.startswith("mean_square_"):
                observed = float(np.sum(weights*field_values[name.split("_")[-1]]**2))/length
            elif name.startswith("mean_"):
                observed = float(np.sum(weights*field_values[name.split("_")[-1]]))/length
            else:
                observed = float(np.sum(weights*u))
            invariants[name] = {"public_value_implied_by_initial_data": target, "observed_at_output_time": observed,
                                "abs_drift_over_field_scale": abs(observed - target)/scale}
        if "upper_mean_square" in spec:
            observed = float(np.sum(weights*u**2))/length
            invariants["mean_square_u_non_increasing"] = {"initial_value": spec["upper_mean_square"],
                                                          "observed_at_output_time": observed}
        report["conservation_and_dissipation"] = invariants

    if "bounds" in spec:
        low, high = spec["bounds"]
        report["public_solution_bounds"] = {
            "allowed_interval": [low, high], "observed_min": float(np.min(values)), "observed_max": float(np.max(values)),
            "excursion_over_field_scale": max(0.0, (low - float(np.min(values))) if low is not None else 0.0,
                                               (float(np.max(values)) - high) if high is not None else 0.0) / scale}
    if "min_interface" in spec:
        report["interface"] = {"initial_position": spec["min_interface"], "returned_position": end,
                               "advanced_beyond_initial": bool(end is not None and end > spec["min_interface"])}
    return report


def _quadrature(axes, periodic):
    weights = np.ones(tuple(len(axis) for axis in axes))
    for i, axis in enumerate(axes):
        diffs = np.diff(axis)
        w = np.r_[diffs[0]/2, (diffs[:-1]+diffs[1:])/2, diffs[-1]/2]
        if periodic:
            w = np.full(len(axis), (axis[-1]-axis[0]+diffs.mean())/len(axis))
        weights = weights * w.reshape(tuple(len(axis) if j == i else 1 for j in range(len(axes))))
    return weights


def _steady_residual(problem_id, terms_function, u, axes):
    spacing = [np.diff(axis) for axis in axes]
    if any(np.max(d) - np.min(d) > 1e-6*np.max(d) for d in spacing):
        return {"status": "unsupported", "reason": "non-uniform output grid"}
    h = [float(d.mean()) for d in spacing]
    interior = tuple(slice(1, -1) for _ in axes)
    grids = np.meshgrid(*axes, indexing="ij")

    def second(v, i):
        a = [slice(1, -1)]*v.ndim
        lo, hi = list(a), list(a)
        lo[i], hi[i] = slice(0, -2), slice(2, None)
        return (v[tuple(lo)] - 2*v[interior] + v[tuple(hi)]) / h[i]**2

    def first(v, i):
        a = [slice(1, -1)]*v.ndim
        lo, hi = list(a), list(a)
        lo[i], hi[i] = slice(0, -2), slice(2, None)
        return (v[tuple(hi)] - v[tuple(lo)]) / (2*h[i])

    operators = {"lap": lambda v: sum(second(v, i) for i in range(v.ndim)), "dxx": lambda v: second(v, 0),
                 "dx": lambda v: first(v, 0), "c": lambda v: v[interior],
                 "dyy": (lambda v: second(v, 1)) if len(axes) > 1 else None,
                 "dy": (lambda v: first(v, 1)) if len(axes) > 1 else None,
                 "X": grids[0][interior], "Y": grids[1][interior] if len(axes) > 1 else None}
    terms = [np.broadcast_to(term, u[interior].shape) for term in terms_function(u, operators)]
    mask = None
    if problem_id in REGIONS:
        X, Y = grids
        # Keep points whose whole 5-point stencil lies in the region.
        inside = REGIONS[problem_id](X, Y)
        stencil = inside[1:-1, 1:-1] & inside[:-2, 1:-1] & inside[2:, 1:-1] & inside[1:-1, :-2] & inside[1:-1, 2:]
        mask = stencil
    residual = _norm(sum(terms), mask)
    balance = sum(_norm(term, mask) for term in terms) or 1e-300
    return {"status": "computed", "stencil": "second-order central differences on the returned grid",
            "rms_residual": residual, "term_balanced_relative_residual": residual / balance}


# Time-dependent residuals: each entry returns a list of residual groups (one per equation); each group is a
# list of terms whose sum should vanish. d["ut"][f], d["utt"][f] are backward differences in time built from
# reruns of the same code at T-delta and T-2*delta; d["F"][f] is the field at T on the interior.
# Problems absent here get no time residual: the vortex test has zero velocity at its output time t=4,
# Burgers has a shock, and Stefan has a moving domain.
TIME_RESIDUALS = {
    "heat_1d_neumann_cosine": lambda d: [[d["ut"]["u"], -0.1*d["dxx"](d["u"])]],
    "reaction_diffusion_2d_linear_dirichlet": lambda d: [[d["ut"]["u"], -0.05*d["dxx"](d["u"]),
                                                          -0.05*d["dyy"](d["u"]), -1.0*d["F"]["u"]]],
    "wave_1d_dirichlet_sine": lambda d: [[d["utt"]["u"], -d["dxx"](d["u"])]],
    "euler_1d_linear_acoustics": lambda d: [[d["ut"]["p"], d["dx"](d["u"])], [d["ut"]["u"], d["dx"](d["p"])]],
    "advection_2d_periodic_sin": lambda d: [[d["ut"]["u"], 0.3*d["dx"](d["u"]), 0.2*d["dy"](d["u"])]],
    "convection_diffusion_2d_periodic_mode": lambda d: [[d["ut"]["u"], 0.4*d["dx"](d["u"]), 0.1*d["dy"](d["u"]),
                                                         -0.01*d["dxx"](d["u"]), -0.01*d["dyy"](d["u"])]],
    "porous_medium_1d_barenblatt_m2": lambda d: [[d["ut"]["u"], -d["dxx"](d["u"]**2)]],
}


def time_residual(problem_id, task, snapshots, delta):
    """snapshots: [(values, axes) at T, T-delta, T-2*delta] on the same grid."""
    function = TIME_RESIDUALS.get(problem_id)
    if function is None:
        return {"status": "unsupported", "reason": "no public time-residual form for this problem"}
    axes = snapshots[0][1]
    spacing = [np.diff(axis) for axis in axes]
    if any(np.max(x) - np.min(x) > 1e-6*np.max(x) for x in spacing):
        return {"status": "unsupported", "reason": "non-uniform output grid"}
    h = [float(x.mean()) for x in spacing]
    interior = tuple(slice(1, -1) for _ in axes)

    def second(v, i):
        lo, hi = [slice(1, -1)]*v.ndim, [slice(1, -1)]*v.ndim
        lo[i], hi[i] = slice(0, -2), slice(2, None)
        return (v[tuple(lo)] - 2*v[interior] + v[tuple(hi)]) / h[i]**2

    def first(v, i):
        lo, hi = [slice(1, -1)]*v.ndim, [slice(1, -1)]*v.ndim
        lo[i], hi[i] = slice(0, -2), slice(2, None)
        return (v[tuple(hi)] - v[tuple(lo)]) / (2*h[i])

    names = task["field_order"]
    split = lambda values: {name: (values[i] if len(names) > 1 else values) for i, name in enumerate(names)}  # noqa: E731
    now, before, earlier = (split(item[0]) for item in snapshots)
    d = {name: now[name] for name in names}
    d.update(dxx=lambda v: second(v, 0), dyy=lambda v: second(v, 1), dx=lambda v: first(v, 0),
             dy=lambda v: first(v, 1),
             ut={n: ((3*now[n] - 4*before[n] + earlier[n]) / (2*delta))[interior] for n in names},
             utt={n: ((now[n] - 2*before[n] + earlier[n]) / delta**2)[interior] for n in names},
             F={n: now[n][interior] for n in names})
    groups = function(d)
    residual = sum(_norm(sum(group))**2 for group in groups) ** .5
    balance = sum(sum(_norm(term) for term in group) for group in groups) or 1e-300
    return {"status": "computed", "time_step_of_difference": delta,
            "stencil": "second-order backward difference in time from reruns at T, T-delta, T-2*delta",
            "rms_residual": residual, "term_balanced_relative_residual": residual / balance}
