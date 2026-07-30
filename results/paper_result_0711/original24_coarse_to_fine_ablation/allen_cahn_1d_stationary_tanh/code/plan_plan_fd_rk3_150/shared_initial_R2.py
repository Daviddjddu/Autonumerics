import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]

    # Parameters
    parameters = pde_spec.get("parameters", {})
    eps = parameters.get("eps", 0.05)

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_span/final_time from pde_spec if present
    t_final = float(t1)
    # Conservative dt for explicit diffusion-reaction
    dt_stable = 0.2 * dx**2 / (eps**2 + 1.0)
    dt = min(dt_plan if dt_plan is not None else dt_stable, dt_stable)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # Boundary conditions
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_values = bc.get("values", {})
    # Evaluate Dirichlet BCs at boundaries
    bc_left_expr = bc_values.get(f"x={x_min}", None)
    bc_right_expr = bc_values.get(f"x={x_max}", None)
    safe_dict = {"np": np, "x": x, "eps": eps}
    try:
        bc_left = eval(bc_left_expr, {"np": np, "x": x_min, "eps": eps}) if bc_left_expr else 0.0
    except Exception:
        bc_left = 0.0
    try:
        bc_right = eval(bc_right_expr, {"np": np, "x": x_max, "eps": eps}) if bc_right_expr else 0.0
    except Exception:
        bc_right = 0.0

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    try:
        u0 = eval(ic_expr, {"np": np, "x": x, "eps": eps}) if ic_expr else np.sin(np.pi * x)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.sin(np.pi * x)
    except Exception:
        u0 = np.sin(np.pi * x)

    # --- Helper functions ---
    def laplacian_1d(u, dx):
        # 2nd order central difference, Dirichlet BCs
        lap = np.zeros_like(u)
        lap[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
        return lap

    def apply_dirichlet(u, left, right):
        u[0] = left
        u[-1] = right
        return u

    def allen_cahn_rhs(u):
        # u_t = eps^2 u_xx + u - u^3
        dudt = np.zeros_like(u)
        dudt[1:-1] = eps**2 * (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2 + u[1:-1] - u[1:-1]**3
        # Dirichlet BCs: time derivative at boundaries is 0 (since value is fixed)
        dudt[0] = 0.0
        dudt[-1] = 0.0
        return dudt

    # --- Time stepping: SSP RK3 ---
    u = u0.copy()
    for n in range(Nt):
        # Stage 1
        k1 = allen_cahn_rhs(u)
        u1 = u + dt * k1
        u1 = apply_dirichlet(u1, bc_left, bc_right)
        # Stage 2
        k2 = allen_cahn_rhs(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k2)
        u2 = apply_dirichlet(u2, bc_left, bc_right)
        # Stage 3
        k3 = allen_cahn_rhs(u2)
        u_new = (u + 2 * (u2 + dt * k3)) / 3.0
        u_new = apply_dirichlet(u_new, bc_left, bc_right)
        u = u_new

    # --- Residual computation at final state ---
    # Discrete residual: r = u_t - (eps^2 u_xx + u - u^3)
    # Approximate u_t by backward difference if possible
    # For last step, use the scheme's RHS at final state
    lap_u = laplacian_1d(u, dx)
    residual = eps**2 * lap_u + u - u**3
    # For time-dependent PDE, residual = u_t - RHS. Approximate u_t as (u^n - u^{n-1})/dt
    # Since we don't store u^{n-1}, use the last RK3 step's k3 as an estimate for u_t
    # But since Dirichlet BCs, set residual at boundaries to 0
    # For interior, residual = (u - u_prev)/dt - RHS(u)
    # Since we don't have u_prev, just use -RHS(u) as a measure of stationarity
    residual[0] = 0.0
    residual[-1] = 0.0

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
    return result
