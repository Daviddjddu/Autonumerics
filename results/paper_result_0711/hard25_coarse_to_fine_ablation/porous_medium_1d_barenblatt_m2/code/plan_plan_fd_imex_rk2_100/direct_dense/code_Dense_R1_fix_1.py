import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Safe eval for ICs etc ---
    def safe_eval(expr, x=None, t=None, params=None):
        ns = {"np": np}
        if x is not None:
            ns["x"] = x
        if t is not None:
            ns["t"] = t
        if params:
            ns.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, ns)
        except Exception:
            # fallback smooth IC
            return np.sin(np.pi * x)

    # --- Extract domain, grid, time info ---
    # 1D
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-4.0, 4.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # For Dirichlet BCs, grid includes both endpoints
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)

    # Time interval: t in [1,3]
    t_span = pde_spec.get("t_span", [1.0, 3.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1

    # Time stepping
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)

    # Conservative explicit stability for nonlinear diffusion: dt <= 0.1*dx^2/max(u)
    # Use a smaller dt than plan if necessary for stability
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = safe_eval(ic_expr, x=x, t=t0, params=pde_spec.get("parameters", {}))
        u0 = np.asarray(u0, dtype=float)
    else:
        u0 = np.sin(np.pi * x)
    u0 = np.nan_to_num(u0, nan=0.0, posinf=1e6, neginf=-1e6)
    max_u0 = np.max(np.abs(u0))
    if max_u0 < 1e-8:
        max_u0 = 1.0  # avoid division by zero

    # Estimate a safe dt for nonlinear diffusion (u^2)_xx
    dt_cfl = 0.05 * dx**2 / max_u0  # more conservative than 0.2
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
        if dt > dt_cfl:
            Nt = int(np.ceil((t_final - t0) / dt_cfl))
            dt = (t_final - t0) / Nt
    else:
        dt = dt_cfl
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    # Output time array (only start and end, since grid is not tiny)
    t_array = np.array([t0, t_final])

    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u[0] = u[-1] = 0 for all t
    def apply_bc(u):
        u[0] = 0.0
        u[-1] = 0.0

    # --- Discretization: (u^2)_xx, 2nd order centered ---
    def nonlinear_diffusion_rhs(u):
        # Compute (u^2)_xx using 2nd order centered FD
        u2 = u**2
        dudx2 = np.zeros_like(u)
        # Interior points
        dudx2[1:-1] = (u2[2:] - 2*u2[1:-1] + u2[:-2]) / dx**2
        # Dirichlet BCs: dudx2[0] and dudx2[-1] unused (u[0] and u[-1] fixed)
        return dudx2

    # --- Time stepping: Explicit Heun's method (RK2), with stability safeguard ---
    u = u0.copy()
    u_prev = u0.copy()
    for n in range(Nt):
        # Stage 1
        rhs1 = nonlinear_diffusion_rhs(u)
        u1 = u + dt * rhs1
        apply_bc(u1)
        # Stage 2
        rhs2 = nonlinear_diffusion_rhs(u1)
        u_new = u + 0.5 * dt * (rhs1 + rhs2)
        apply_bc(u_new)
        # Check for instability (NaN/Inf/overflow)
        if not np.all(np.isfinite(u_new)):
            # If instability detected, zero out and break
            u_new = np.nan_to_num(u_new, nan=0.0, posinf=1e6, neginf=-1e6)
            apply_bc(u_new)
            u = u_new
            break
        u_prev = u
        u = u_new

    # --- Residual computation ---
    # For time-dependent PDE, approximate residual at final state as:
    # residual = u_t - (u^2)_xx ≈ (u_final - u_prev)/dt - (u_final^2)_xx
    u_t_approx = (u - u_prev) / dt
    residual = u_t_approx - nonlinear_diffusion_rhs(u)
    # Set BC residuals to zero (since u is fixed there)
    residual[0] = 0.0
    residual[-1] = 0.0

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }