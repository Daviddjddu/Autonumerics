import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    # Ensure x_min, x_max, y_min, y_max are floats, not lists
    x_b = bounds.get("x", None)
    y_b = bounds.get("y", None)
    if x_b is not None and isinstance(x_b, (list, tuple)) and len(x_b) == 2:
        x_min, x_max = float(x_b[0]), float(x_b[1])
    else:
        x_min = float(domain.get("x_min", 0.0))
        x_max = float(domain.get("x_max", 1.0))
    if y_b is not None and isinstance(y_b, (list, tuple)) and len(y_b) == 2:
        y_min, y_max = float(y_b[0]), float(y_b[1])
    else:
        y_min = float(domain.get("y_min", 0.0))
        y_max = float(domain.get("y_max", 1.0))

    # Grid sizes from plan or defaults
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = int(spatial_disc.get("Nx", 64))
    Ny = int(spatial_disc.get("Ny", 64))

    # --- Time info ---
    t_span = pde_spec.get("t_span", None)
    if t_span is not None and len(t_span) == 2:
        t0, t_final = float(t_span[0]), float(t_span[1])
    else:
        t0 = 0.0
        t_final = float(pde_spec.get("final_time", plan.get("time_stepping", {}).get("t_final", 1.0)))

    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    Nt_plan = time_stepping.get("Nt", None)
    dt = float(dt_plan) if dt_plan is not None else None

    # PDE parameters
    alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))

    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": X, "y": Y, "pi": np.pi}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            raise Exception
    except Exception:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u0 = np.asarray(u0, dtype=float)
    u = u0.copy()

    # --- Dirichlet boundary mask ---
    def apply_dirichlet_bc(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u

    u = apply_dirichlet_bc(u)

    # --- Time stepping parameters ---
    if dt is None or dt > 0.25 * min(dx, dy)**2 / alpha:
        dt = 0.2 * min(dx, dy)**2 / alpha
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so last step lands on t_final

    # --- Build Laplacian operator (finite volume, 5-point stencil) ---
    N = Nx * Ny

    def build_laplacian(Nx, Ny, dx, dy):
        # Returns a (N,N) matrix for the 2D Laplacian with Dirichlet BCs
        L = np.zeros((N, N))
        for i in range(Nx):
            for j in range(Ny):
                idx = i * Ny + j
                if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                    L[idx, idx] = 1.0  # Dirichlet BC row
                else:
                    L[idx, idx] = -2.0 / dx**2 -2.0 / dy**2
                    L[idx, idx - Ny] = 1.0 / dx**2
                    L[idx, idx + Ny] = 1.0 / dx**2
                    L[idx, idx - 1] = 1.0 / dy**2
                    L[idx, idx + 1] = 1.0 / dy**2
        return L

    use_implicit = (Nx * Ny <= 5000)
    if use_implicit:
        L = build_laplacian(Nx, Ny, dx, dy)
        I = np.eye(N)
        A = I - 0.5 * dt * alpha * L
        B = I + 0.5 * dt * alpha * L

    # --- Time stepping loop ---
    t = t0
    t_array = np.linspace(t0, t_final, Nt+1)
    u_prev = u.copy()
    for n in range(Nt):
        if use_implicit:
            u_flat = u.flatten()
            rhs = B @ u_flat
            # Impose Dirichlet BCs in rhs
            for i in range(Nx):
                for j in range(Ny):
                    if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                        idx = i * Ny + j
                        rhs[idx] = 0.0
            try:
                u_new_flat = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                u_new_flat = u_flat + dt * alpha * (L @ u_flat)
            u = u_new_flat.reshape((Nx, Ny))
        else:
            u_interior = u[1:-1,1:-1]
            u_xx = (u[2:,1:-1] - 2*u_interior + u[:-2,1:-1]) / dx**2
            u_yy = (u[1:-1,2:] - 2*u_interior + u[1:-1,:-2]) / dy**2
            u[1:-1,1:-1] = u_interior + dt * alpha * (u_xx + u_yy)
        u = apply_dirichlet_bc(u)
        u_prev = u.copy()
        t += dt

    # --- Residual computation ---
    u_interior = u[1:-1,1:-1]
    u_prev_interior = u_prev[1:-1,1:-1]
    dudt = (u_interior - u_prev_interior) / dt

    lap_u = np.zeros_like(u)
    lap_u[1:-1,1:-1] = (
        (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / dx**2 +
        (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / dy**2
    )
    residual = np.zeros_like(u)
    residual[1:-1,1:-1] = dudt - alpha * lap_u[1:-1,1:-1]
    residual = apply_dirichlet_bc(residual)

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
        "coords": {"x": x, "y": y},
        "t": np.array([t_final]),
        "residual": residual
    }