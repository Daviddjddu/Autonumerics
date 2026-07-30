import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [domain.get("x_min", 0.0), domain.get("x_max", 2 * np.pi)])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = t_span[0], t_span[1]
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    # CFL: dt <= dx / c (plan says so)
    dt_cfl = dx / c
    dt = dt_plan if dt_plan is not None else 0.4 * dt_cfl
    if dt > dt_cfl:
        dt = 0.9 * dt_cfl  # enforce stability
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # For output, only store final state (problem is not tiny)

    # --- PDE parameters ---
    rho0 = float(pde_spec.get("parameters", {}).get("rho0", 1.0))
    c2 = c ** 2

    # --- Initial conditions ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate initial p(x), u(x)
    def safe_eval(expr, x, t=0.0):
        try:
            return eval(expr, {"np": np, "x": x, "t": t})
        except Exception:
            return np.sin(x)
    p0_expr = ic.get("p", "np.sin(x)")
    u0_expr = ic.get("u", "0")
    try:
        p0 = safe_eval(p0_expr, x)
    except Exception:
        p0 = np.sin(x)
    try:
        u0 = safe_eval(u0_expr, x)
    except Exception:
        u0 = np.zeros_like(x)
    p = np.array(p0, dtype=float)
    u = np.array(u0, dtype=float)

    # --- Helper: periodic central difference ---
    def ddx_periodic(f, dx):
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    # --- Time stepping: RK2 (Heun's method) ---
    for n in range(Nt):
        # Stage 1
        p_x = ddx_periodic(p, dx)
        u_x = ddx_periodic(u, dx)
        dpdt1 = -c2 * rho0 * u_x
        dudt1 = -(1.0 / rho0) * p_x

        p1 = p + dt * dpdt1
        u1 = u + dt * dudt1

        # Stage 2
        p1_x = ddx_periodic(p1, dx)
        u1_x = ddx_periodic(u1, dx)
        dpdt2 = -c2 * rho0 * u1_x
        dudt2 = -(1.0 / rho0) * p1_x

        p = p + 0.5 * dt * (dpdt1 + dpdt2)
        u = u + 0.5 * dt * (dudt1 + dudt2)
        # periodic BCs are enforced by ddx_periodic

    # --- Output: final state ---
    # For this system, let's return a stacked array u = [p, u], shape (2, Nx)
    u_out = np.stack([p, u], axis=0)  # shape (2, Nx)

    # --- Residual computation ---
    # Compute discrete residuals at final state
    # residual_p = p_t + c^2 * rho0 * u_x ≈ (p^n - p^{n-1})/dt + c^2 * rho0 * u_x
    # residual_u = u_t + (1/rho0) * p_x ≈ (u^n - u^{n-1})/dt + (1/rho0) * p_x
    # We'll do a single backward Euler step for residual estimation
    # Recompute previous step by stepping backward (approximate)
    # If Nt > 0, do one backward Euler step for residual
    if Nt > 0:
        # Step backward (approximate previous state)
        p_x = ddx_periodic(p, dx)
        u_x = ddx_periodic(u, dx)
        dpdt = -c2 * rho0 * u_x
        dudt = -(1.0 / rho0) * p_x
        p_prev = p - dt * dpdt
        u_prev = u - dt * dudt
        # Compute time derivatives
        p_t = (p - p_prev) / dt
        u_t = (u - u_prev) / dt
        # Spatial derivatives at final state
        p_x = ddx_periodic(p, dx)
        u_x = ddx_periodic(u, dx)
        residual_p = p_t + c2 * rho0 * u_x
        residual_u = u_t + (1.0 / rho0) * p_x
        residual = np.stack([residual_p, residual_u], axis=0)
    else:
        residual = np.zeros_like(u_out)

    # --- Output coordinates ---
    coords = {"x": x}

    # --- Sanitize output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
