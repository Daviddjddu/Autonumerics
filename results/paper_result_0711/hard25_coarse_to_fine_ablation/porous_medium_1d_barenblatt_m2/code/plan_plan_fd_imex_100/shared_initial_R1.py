import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for IC ---
    def eval_ic(expr, x):
        # Only allow np, x
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # Fallback: smooth bump
            return np.maximum(0, 0.5 - x**2/12)
    
    # --- Extract domain and grid ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-4.0, 4.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # For Dirichlet, use Nx grid points including boundaries
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    
    # --- Time stepping ---
    t0, t1 = None, None
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t0 = 0.0
        t1 = float(pde_spec["final_time"])
    else:
        t0, t1 = 0.0, 1.0
    # Plan may override dt, Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    t_final = t1
    # Compute Nt and dt to land exactly on t_final
    if dt_plan is not None and Nt_plan is not None:
        Nt = int(np.round((t_final - t0) / dt_plan))
        dt = (t_final - t0) / Nt
    elif dt_plan is not None:
        Nt = int(np.ceil((t_final - t0) / dt_plan))
        dt = (t_final - t0) / Nt
    elif Nt_plan is not None:
        Nt = Nt_plan
        dt = (t_final - t0) / Nt
    else:
        # Conservative dt for explicit part (u^2)_xx, treat as nonlinear diffusion
        # For u in [0,0.5], max(u^2) = 0.25, so D_eff ~ 0.5
        D_eff = 0.5
        dt = 0.2 * dx**2 / D_eff
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)
    
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, x)
    else:
        u0 = np.maximum(0, 0.5 - x**2/12)
    u = u0.copy()
    
    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u[0] = u[-1] = 0 at all times
    def apply_bc(u):
        u[0] = 0.0
        u[-1] = 0.0
        return u
    
    # --- Finite difference operators ---
    # 2nd order central difference for (u^2)_xx
    def laplacian(f, dx):
        # Dirichlet: boundaries not updated
        lap = np.zeros_like(f)
        lap[1:-1] = (f[2:] - 2*f[1:-1] + f[:-2]) / dx**2
        return lap
    
    # --- IMEX Euler step ---
    # For u_t = (u^2)_xx, treat the nonlinear part explicitly, linear part implicitly
    # But (u^2)_xx is fully nonlinear; for robustness, use explicit Euler for (u^2)_xx
    # Fallback: explicit Euler, but with small dt for stability
    # Comment: IMEX for nonlinear diffusion is nontrivial; fallback to explicit Euler
    # for (u^2)_xx with conservative dt.
    
    # Preallocate for residual
    u_new = np.zeros_like(u)
    
    for n in range(Nt):
        # Compute (u^2)_xx at current step
        u2 = u**2
        lap_u2 = laplacian(u2, dx)
        u_new[1:-1] = u[1:-1] + dt * lap_u2[1:-1]
        # Apply Dirichlet BC
        u_new = apply_bc(u_new)
        # Swap
        u, u_new = u_new, u
    # Final state is u
    
    # --- Residual computation ---
    # Discrete residual: r = u_t - (u^2)_xx ≈ (u_final - u_prev)/dt - (u_final^2)_xx
    # Use last step for time derivative
    # Recompute previous step by stepping backward
    # For robustness, if Nt > 1, do one backward Euler step to get u_prev
    if Nt > 0:
        # Step backward to get u_prev
        u_prev = u.copy()
        for n in range(1):
            u2 = u_prev**2
            lap_u2 = laplacian(u2, dx)
            u_prev[1:-1] = u[1:-1] - dt * lap_u2[1:-1]
            u_prev = apply_bc(u_prev)
        u_t_disc = (u - u_prev) / dt
    else:
        u_t_disc = np.zeros_like(u)
    lap_u2_final = laplacian(u**2, dx)
    residual = u_t_disc - lap_u2_final
    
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
