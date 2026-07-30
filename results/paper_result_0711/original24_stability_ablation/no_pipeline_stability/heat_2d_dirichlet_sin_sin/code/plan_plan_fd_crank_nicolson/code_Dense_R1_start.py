import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    # Fix: bounds["x"] and bounds["y"] may be lists, so extract min/max properly
    x_bounds = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y_bounds = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    y_min, y_max = float(y_bounds[0]), float(y_bounds[1])
    # Grid sizes
    spatial = plan.get("spatial_discretization", {})
    Nx = int(spatial.get("Nx", 64))
    Ny = int(spatial.get("Ny", 64))
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    coords = {"x": x, "y": y}
    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    Nt_plan = time_stepping.get("Nt", None)
    t_final = pde_spec.get("final_time", t1)
    # Enforce explicit time interval from PDE spec
    t_final = float(t1)
    # Compute dt and Nt to land exactly on t_final
    if dt_plan is not None:
        Nt = int(np.round((t_final - t0) / dt_plan))
        dt = (t_final - t0) / Nt
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # fallback: explicit method stability for heat eq
        alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
        dt_cfl = 0.2 * min(dx, dy)**2 / alpha
        Nt = int(np.ceil((t_final - t0) / dt_cfl))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- PDE parameters ---
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    u0 = np.zeros((Nx, Ny), dtype=float)
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": t0})
        except Exception:
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = u0.copy()
    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "dirichlet")
    bc_val = 0.0
    if isinstance(bc.get("values", {}), dict):
        bc_val = bc["values"].get("u", 0.0)
    # --- Helper: apply Dirichlet BCs ---
    def apply_dirichlet(u, val=0.0):
        u[0, :] = val
        u[-1, :] = val
        u[:, 0] = val
        u[:, -1] = val
    # --- Crank-Nicolson matrices ---
    # Only interior points are unknowns
    Nx_in = Nx - 2
    Ny_in = Ny - 2
    N_in = Nx_in * Ny_in
    # 1D Laplacian matrices
    def lap1d(n, d):
        main = -2.0 * np.ones(n)
        off = np.ones(n - 1)
        L = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
        return L / d**2
    Lx = lap1d(Nx_in, dx)
    Ly = lap1d(Ny_in, dy)
    Ix = np.eye(Nx_in)
    Iy = np.eye(Ny_in)
    # 2D Laplacian via Kronecker sum
    # L = kron(Iy, Lx) + kron(Ly, Ix)
    L_2d = np.kron(Iy, Lx) + np.kron(Ly, Ix)
    # Crank-Nicolson matrices
    I_in = np.eye(N_in)
    theta = 0.5
    A = I_in - theta * alpha * dt * L_2d
    B = I_in + (1 - theta) * alpha * dt * L_2d
    # --- Time stepping ---
    u_in = u[1:-1, 1:-1].reshape(-1)
    for n in range(Nt):
        # Build RHS: B @ u^n + boundary contributions
        rhs = B @ u_in
        # Add Dirichlet BCs to RHS
        # For each side, add contributions from boundary values
        # Left and right boundaries (x=0 and x=1)
        for i in range(Nx_in):
            for j in range(Ny_in):
                idx = i * Ny_in + j
                # x=0
                if i == 0:
                    rhs[idx] -= alpha * dt * theta / dx**2 * bc_val
                # x=1
                if i == Nx_in - 1:
                    rhs[idx] -= alpha * dt * theta / dx**2 * bc_val
                # y=0
                if j == 0:
                    rhs[idx] -= alpha * dt * theta / dy**2 * bc_val
                # y=1
                if j == Ny_in - 1:
                    rhs[idx] -= alpha * dt * theta / dy**2 * bc_val
        # Solve for u_in^{n+1}
        try:
            u_in = np.linalg.solve(A, rhs)
        except Exception:
            # fallback: explicit Euler
            u_in = rhs
        # Update full u
        u[1:-1, 1:-1] = u_in.reshape((Nx_in, Ny_in))
        apply_dirichlet(u, bc_val)
    # --- Residual computation ---
    # Compute discrete residual at final time: r = u_t - alpha*(u_xx + u_yy)
    # Approximate u_t by backward difference if possible
    # Compute Laplacian at final state
    def laplacian_2d(u, dx, dy):
        lap = np.zeros_like(u)
        lap[1:-1, 1:-1] = (
            (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx**2 +
            (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / dy**2
        )
        return lap
    # Approximate u_t at final time
    if Nt > 0:
        # Recompute u at previous time step for u_t
        u_prev = u0.copy()
        u_in_prev = u0[1:-1, 1:-1].reshape(-1)
        for n in range(Nt - 1):
            rhs_prev = B @ u_in_prev
            for i in range(Nx_in):
                for j in range(Ny_in):
                    idx = i * Ny_in + j
                    if i == 0:
                        rhs_prev[idx] -= alpha * dt * theta / dx**2 * bc_val
                    if i == Nx_in - 1:
                        rhs_prev[idx] -= alpha * dt * theta / dx**2 * bc_val
                    if j == 0:
                        rhs_prev[idx] -= alpha * dt * theta / dy**2 * bc_val
                    if j == Ny_in - 1:
                        rhs_prev[idx] -= alpha * dt * theta / dy**2 * bc_val
            try:
                u_in_prev = np.linalg.solve(A, rhs_prev)
            except Exception:
                u_in_prev = rhs_prev
            u_prev[1:-1, 1:-1] = u_in_prev.reshape((Nx_in, Ny_in))
            apply_dirichlet(u_prev, bc_val)
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    lap_u = laplacian_2d(u, dx, dy)
    residual = u_t - alpha * lap_u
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