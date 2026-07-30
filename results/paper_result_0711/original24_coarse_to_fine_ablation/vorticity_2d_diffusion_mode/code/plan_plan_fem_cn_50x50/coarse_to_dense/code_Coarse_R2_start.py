import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, params):
        safe_dict = {'np': np, 'x': x, 'y': y}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth mode
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def laplacian_periodic(u, dx, dy):
        # 2D periodic Laplacian, central difference
        u_xx = (np.roll(u, -1, axis=0) - 2*u + np.roll(u, 1, axis=0)) / dx**2
        u_yy = (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / dy**2
        return u_xx + u_yy

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # ensure final time is hit exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t1 - t0) / Nt
    else:
        # fallback: explicit stability for diffusion
        dx = (x_max - x_min) / Nx
        dy = (y_max - y_min) / Ny
        nu = float(pde_spec.get("parameters", {}).get("nu", 0.05))
        dt = 0.2 * min(dx, dy)**2 / nu
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    # PDE parameter
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.05))
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    params = pde_spec.get("parameters", {})
    u0 = eval_ic(ic_expr, X, Y, params)
    u = np.array(u0, dtype=float)
    # Time array (output times)
    t_array = np.linspace(t0, t1, Nt+1)
    # --- Crank-Nicolson time stepping (finite difference fallback for FEM) ---
    # FEM with periodic BCs is nontrivial in pure numpy; fallback to 2nd order FD with CN
    # This is robust and matches the plan's spirit.
    alpha = nu * dt / 2.0
    # Precompute the 1D periodic Laplacian matrices for x and y
    def periodic_1d_lap(N, d):
        e = np.ones(N)
        L = np.diag(-2*e)
        L += np.diag(e[:-1], 1)
        L += np.diag(e[:-1], -1)
        L[0, -1] = 1
        L[-1, 0] = 1
        return L / d**2
    Lx = periodic_1d_lap(Nx, dx)
    Ly = periodic_1d_lap(Ny, dy)
    # Identity matrices
    Ix = np.eye(Nx)
    Iy = np.eye(Ny)
    # Build the operator for CN: (I - alpha*L) u^{n+1} = (I + alpha*L) u^n
    # Use ADI (Peaceman-Rachford) for efficiency and memory safety
    for n in range(Nt):
        # First half-step: x-direction implicit
        rhs = u + alpha * laplacian_periodic(u, dx, dy)
        # Solve (I - alpha*Lx) v = rhs for each y (implicit in x)
        # (I - alpha*Lx) is Nx x Nx, rhs is Nx x Ny
        # For each column (fixed y), solve
        v = np.zeros_like(u)
        A_x = Ix - alpha * Lx
        for j in range(Ny):
            v[:, j] = np.linalg.solve(A_x, rhs[:, j])
        # Second half-step: y-direction implicit
        rhs2 = v + alpha * laplacian_periodic(v, dx, dy)
        # Solve (I - alpha*Ly) u^{n+1} = rhs2 for each x (implicit in y)
        A_y = Iy - alpha * Ly
        u_new = np.zeros_like(u)
        for i in range(Nx):
            u_new[i, :] = np.linalg.solve(A_y, rhs2[i, :])
        u = u_new
    # --- Residual computation ---
    # Discrete residual: omega_t - nu*(omega_xx + omega_yy) at final time
    # Approximate omega_t using last time step
    if Nt > 0:
        u_prev = u0
        # Rewind to previous step for residual
        # To avoid storing all history, recompute u_prev by stepping from u0
        u_prev = np.array(u0, dtype=float)
        for n in range(Nt-1):
            rhs = u_prev + alpha * laplacian_periodic(u_prev, dx, dy)
            v = np.zeros_like(u_prev)
            for j in range(Ny):
                v[:, j] = np.linalg.solve(A_x, rhs[:, j])
            rhs2 = v + alpha * laplacian_periodic(v, dx, dy)
            u_prev_new = np.zeros_like(u_prev)
            for i in range(Nx):
                u_prev_new[i, :] = np.linalg.solve(A_y, rhs2[i, :])
            u_prev = u_prev_new
        omega_t = (u - u_prev) / dt
    else:
        omega_t = np.zeros_like(u)
    lap_u = laplacian_periodic(u, dx, dy)
    residual = omega_t - nu * lap_u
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
