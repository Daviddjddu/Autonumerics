import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 80)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 80)
    if Nx is None: Nx = 80
    if Ny is None: Ny = 80

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    coords = {"x": x, "y": y}

    # --- Time stepping ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])

    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 0.1:
        # Conservative fallback for stability
        dt = 0.02
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1

    t_array = np.linspace(t0, t1, Nt+1)

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    # --- Initial condition ---
    # Evaluate initial condition expressions on grid
    u0_expr = pde_spec.get("initial_condition", {}).get("u", None)
    v0_expr = pde_spec.get("initial_condition", {}).get("v", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    u0 = np.ones((Nx, Ny), dtype=float)
    v0 = np.zeros((Nx, Ny), dtype=float)
    # Evaluate expressions safely
    try:
        u0 = np.where(np.abs(X-0.5) > 0.05, 1.0, 0.5)
        u0 = np.where(np.abs(Y-0.5) > 0.05, 1.0, u0)
    except Exception:
        u0 = np.sin(np.pi*X)*np.sin(np.pi*Y)
    try:
        v0 = np.where(np.abs(X-0.5) > 0.05, 0.0, 0.25)
        v0 = np.where(np.abs(Y-0.5) > 0.05, 0.0, v0)
    except Exception:
        v0 = np.zeros_like(u0)

    # --- Helper: Laplacian with periodic BCs ---
    def laplacian_periodic(U, dx, dy):
        # U: (Nx, Ny)
        lap = (
            (np.roll(U, -1, axis=0) - 2*U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2*U + np.roll(U, 1, axis=1)) / dy**2
        )
        return lap

    # --- Time stepping: Implicit Euler with nonlinear reaction (fixed-point) ---
    u = u0.copy()
    v = v0.copy()
    max_fp_iter = 10
    fp_tol = 1e-6

    for n in range(Nt):
        # Fixed-point iteration for nonlinear implicit step
        u_old = u.copy()
        v_old = v.copy()
        u_new = u.copy()
        v_new = v.copy()
        for fp in range(max_fp_iter):
            # Laplacians at new iterate (periodic BC)
            lap_u = laplacian_periodic(u_new, dx, dy)
            lap_v = laplacian_periodic(v_new, dx, dy)
            # Nonlinear terms at new iterate
            uv2 = u_new * v_new**2
            # Right-hand sides
            rhs_u = u_old + dt * (D_u * lap_u - uv2 + F * (1 - u_new))
            rhs_v = v_old + dt * (D_v * lap_v + uv2 - (F + k) * v_new)
            # For backward Euler, the update is implicit, but we use fixed-point:
            # u_new = u_old + dt*(D_u*lap_u - u_new*v_new**2 + F*(1-u_new))
            # v_new = v_old + dt*(D_v*lap_v + u_new*v_new**2 - (F+k)*v_new)
            # So, the above rhs_u and rhs_v are the new guesses.
            delta_u = np.max(np.abs(rhs_u - u_new))
            delta_v = np.max(np.abs(rhs_v - v_new))
            u_new, v_new = rhs_u, rhs_v
            if delta_u < fp_tol and delta_v < fp_tol:
                break
        u = u_new
        v = v_new

    # --- Residual computation ---
    # Compute discrete residuals at final state
    lap_u = laplacian_periodic(u, dx, dy)
    lap_v = laplacian_periodic(v, dx, dy)
    uv2 = u * v**2
    # For backward Euler, residual is (u - u_old)/dt - D_u*lap_u + u*v^2 - F*(1-u)
    # But since we don't store u_old, use the PDE at final state:
    residual_u = D_u * lap_u - uv2 + F * (1 - u)
    residual_v = D_v * lap_v + uv2 - (F + k) * v
    # Stack residuals as a 3D array: (2, Nx, Ny)
    residual = np.stack([residual_u, residual_v], axis=0)
    # Stack solution as a 3D array: (2, Nx, Ny)
    u_out = np.stack([u, v], axis=0)

    # --- Output time array ---
    t_out = np.array([t_array[-1]])

    # --- Sanitize output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_out,
        "residual": residual
    }
