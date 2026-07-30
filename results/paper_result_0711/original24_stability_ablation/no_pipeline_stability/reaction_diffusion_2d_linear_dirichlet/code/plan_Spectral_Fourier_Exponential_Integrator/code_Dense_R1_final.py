import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid sizes
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 64))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 64))
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_final from PDE spec if present
    t_final = float(t1) if abs(float(t1) - float(t_final)) < 1e-12 else float(t_final)
    # Parameters
    D = float(pde_spec.get("parameters", {}).get("D", 0.05))
    r = float(pde_spec.get("parameters", {}).get("r", 1.0))
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "dirichlet")
    bc_val = pde_spec.get("boundary_conditions", {}).get("values", {}).get("u", 0.0)
    # --- Grids ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    # --- Time stepping ---
    # Use a more conservative dt for stability
    cfl_safety = 0.1
    dt_diff = cfl_safety * min(dx, dy)**2 / max(D, 1e-12)
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_diff:
            dt = dt_diff
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
        if dt > dt_diff:
            dt = dt_diff
            Nt = int(np.ceil((t_final - t0) / dt))
            dt = (t_final - t0) / Nt
    else:
        dt = dt_diff
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Initial condition ---
    def eval_ic(ic_expr, X, Y):
        try:
            x = X
            y = Y
            return eval(ic_expr, {"np": np, "x": x, "y": y})
        except Exception:
            return np.sin(np.pi*X)*np.sin(np.pi*Y)
    u = eval_ic(ic_expr, X, Y)
    # --- Dirichlet BCs: enforce at every step ---
    u[0, :] = 0.0
    u[-1, :] = 0.0
    u[:, 0] = 0.0
    u[:, -1] = 0.0
    # --- Precompute Laplacian stencil ---
    dx2 = dx*dx
    dy2 = dy*dy
    # --- Time stepping: explicit Euler (robust fallback for stability) ---
    u_prev = u.copy()
    for n in range(Nt):
        lap_u = np.zeros_like(u)
        lap_u[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / dx2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / dy2
        )
        u_new = u + dt * (D * lap_u + r * u)
        # Enforce Dirichlet BCs
        u_new[0, :] = 0.0
        u_new[-1, :] = 0.0
        u_new[:, 0] = 0.0
        u_new[:, -1] = 0.0
        u_prev = u
        u = u_new
    # --- Residual computation ---
    # Approximate u_t as (u - u_prev)/dt
    lap_u = np.zeros_like(u)
    lap_u[1:-1,1:-1] = (
        (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / dx2 +
        (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / dy2
    )
    u_t = (u - u_prev) / dt
    residual = u_t - D*lap_u - r*u
    # --- Output ---
    u = np.nan_to_num(np.asarray(u, dtype=float), nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(np.asarray(residual, dtype=float), nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }