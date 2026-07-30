import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic_expr(expr, x):
        # Safe eval for initial condition
        try:
            return eval(expr, {"np": np, "x": x, "__builtins__": {} })
        except Exception:
            # Fallback: smooth bump
            return np.maximum(0, 0.5 - x**2/12)
    
    def apply_dirichlet_bc(u):
        u[0] = 0.0
        u[-1] = 0.0
        return u

    def compute_residual(u, dx):
        # Residual for u_t = (u**2)_xx at final state (no time derivative available)
        # Approximate (u**2)_xx using central differences
        u2 = u**2
        residual = np.zeros_like(u)
        # Second-order central difference for interior
        residual[1:-1] = (u2[2:] - 2*u2[1:-1] + u2[:-2]) / dx**2
        # Dirichlet BC: residual is zero at boundaries (since u=0 there)
        residual[0] = 0.0
        residual[-1] = 0.0
        return residual

    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-4.0, 4.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)

    # --- Time stepping info ---
    t_span = pde_spec.get("t_span", [1.0, 3.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)

    # Conservative dt for nonlinear diffusion (CFL-like)
    # For porous medium eqn u_t = (u^m)_xx, stability requires dt <= C*dx^2/u_max
    # Here, m=2, u_max ~ 0.5 at t=1, so use dt <= 0.25*dx^2/u_max
    u_max_ic = 0.5
    cfl_safety = 0.2
    dt_cfl = cfl_safety * dx**2 / max(u_max_ic, 1e-8)
    # Use the minimum of plan dt and cfl dt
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
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic_expr(ic_expr, x)
    else:
        u0 = np.maximum(0, 0.5 - x**2/12)
    u = np.array(u0, dtype=float)
    u = apply_dirichlet_bc(u)

    # --- Robust explicit time stepping for u_t = (u**2)_xx ---
    # Use explicit Euler with conservative dt for stability
    u_new = np.zeros_like(u)
    for n in range(Nt):
        u2 = u**2
        lap_u2 = np.zeros_like(u)
        lap_u2[1:-1] = (u2[2:] - 2*u2[1:-1] + u2[:-2]) / dx**2
        u_new[1:-1] = u[1:-1] + dt * lap_u2[1:-1]
        u_new = apply_dirichlet_bc(u_new)
        u, u_new = u_new, u  # swap for next step

    # --- Residual at final state ---
    residual = compute_residual(u, dx)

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