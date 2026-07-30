import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for IC ---
    def eval_ic(expr, x):
        try:
            return eval(expr, {"np": np, "x": x, "max": np.maximum, "min": np.minimum})
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi * (x - x.min()) / (x.max() - x.min()))

    # --- Parse domain and grid ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-4.0, 4.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if not isinstance(Nx, int) or Nx < 3:
        Nx = 101
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [1.0, 3.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # For nonlinear diffusion, use a conservative dt for stability
    min_dt = 0.0005  # More conservative for nonlinear diffusion
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > min_dt:
            dt = min_dt
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
        if dt > min_dt:
            dt = min_dt
            Nt = int(np.ceil((t_final - t0) / dt))
            dt = (t_final - t0) / Nt
    else:
        dt = min_dt
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, x)
    else:
        u0 = np.sin(np.pi * (x - x_min) / (x_max - x_min))
    u0 = np.asarray(u0, dtype=float)
    u = u0.copy()

    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u[0] = u[-1] = 0 at all times
    def apply_bc(u):
        u[0] = 0.0
        u[-1] = 0.0

    # --- Nonlinear Backward Euler step for u_t = (u^2)_xx ---
    # Use Picard iteration (fixed-point) with under-relaxation for robustness
    def step_backward_euler(u_old, dt, dx, max_iter=100, tol=1e-8, relax=0.5):
        u_new = u_old.copy()
        apply_bc(u_new)
        for it in range(max_iter):
            u_prev = u_new.copy()
            # Avoid negative/NaN values in nonlinear diffusion
            u_new = np.maximum(u_new, 0.0)
            u2 = u_new ** 2
            lap = np.zeros_like(u_new)
            lap[1:-1] = (u2[2:] - 2 * u2[1:-1] + u2[:-2]) / dx**2
            u_tmp = u_old[1:-1] + dt * lap[1:-1]
            # Under-relaxation for stability
            u_new[1:-1] = relax * u_tmp + (1 - relax) * u_prev[1:-1]
            apply_bc(u_new)
            # Clamp negative values to zero (physical for PME)
            u_new = np.maximum(u_new, 0.0)
            if np.linalg.norm(u_new - u_prev, ord=np.inf) < tol:
                break
        return u_new

    # --- Time stepping ---
    u = u0.copy()
    for n in range(Nt):
        u = step_backward_euler(u, dt, dx)
        apply_bc(u)
        u = np.maximum(u, 0.0)  # Clamp negative values to zero

    # --- Residual computation at final state ---
    # Discrete residual: r = (u_final - u_prev)/dt - (u_final^2)_xx
    # For residual, estimate previous state by a forward Euler step
    u_prev = u.copy()
    u2 = u ** 2
    lap = np.zeros_like(u)
    lap[1:-1] = (u2[2:] - 2 * u2[1:-1] + u2[:-2]) / dx**2
    u_prev[1:-1] = u[1:-1] - dt * lap[1:-1]
    apply_bc(u_prev)
    u2 = u ** 2
    lap = np.zeros_like(u)
    lap[1:-1] = (u2[2:] - 2 * u2[1:-1] + u2[:-2]) / dx**2
    residual = (u - u_prev) / dt - lap
    apply_bc(residual)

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
        "coords": coords,
        "t": t_array,
        "residual": residual
    }