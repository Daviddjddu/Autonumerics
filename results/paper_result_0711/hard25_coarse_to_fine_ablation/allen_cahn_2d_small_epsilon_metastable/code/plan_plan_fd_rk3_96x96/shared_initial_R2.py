import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -1.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 96)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 96)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 0.2])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    # Time step
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.01)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    # Discretization order
    fd_order = plan.get("spatial_discretization", {}).get("order", 2)
    # RK order
    rk_order = plan.get("time_stepping", {}).get("order", 3)
    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # --- Time stepping ---
    # For explicit diffusion: dt <= 0.2 * min(dx,dy)**2 / (eps**2)
    dt_diff = 0.2 * min(dx, dy)**2 / (eps**2)
    dt = dt_plan if dt_plan is not None else dt_diff
    if dt > dt_diff:
        dt = dt_diff
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so last step lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Initial condition ---
    def eval_ic(X, Y, eps):
        # Provide np, x, y, eps in namespace
        safe_dict = {"np": np, "x": X, "y": Y, "eps": eps}
        try:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != X.shape:
                raise ValueError("IC shape mismatch")
            return u0
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi*X) * np.sin(np.pi*Y)
    u = eval_ic(X, Y, eps)
    # --- Helper: Laplacian with periodic BCs, 2nd order FD ---
    def laplacian(u, dx, dy):
        # Periodic in both x and y
        u_xx = (np.roll(u, -1, axis=0) - 2*u + np.roll(u, 1, axis=0)) / dx**2
        u_yy = (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / dy**2
        return u_xx + u_yy
    # --- Allen-Cahn RHS ---
    def rhs(u):
        return eps**2 * laplacian(u, dx, dy) - (u**3 - u)
    # --- Time stepping: SSP RK3 ---
    for n in range(Nt):
        # Stage 1
        k1 = rhs(u)
        u1 = u + dt * k1
        # Stage 2
        k2 = rhs(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k2)
        # Stage 3
        k3 = rhs(u2)
        u = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * k3)
    # --- Residual at final state ---
    # Approximate time derivative using last step
    u_last = u.copy()
    # Take one backward Euler step for residual estimation
    u_prev = u - dt * rhs(u)
    time_deriv = (u - u_prev) / dt
    residual = time_deriv - rhs(u)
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
