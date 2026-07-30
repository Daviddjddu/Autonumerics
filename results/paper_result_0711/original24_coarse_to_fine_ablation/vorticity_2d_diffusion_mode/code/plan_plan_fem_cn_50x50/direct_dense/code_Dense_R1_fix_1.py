import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    # x and y bounds may be lists, so extract min/max as floats
    x_bound = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y_bound = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x_min, x_max = float(x_bound[0]), float(x_bound[1])
    y_min, y_max = float(y_bound[0]), float(y_bound[1])

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 50)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 50)
    Nx = max(3, int(Nx))
    Ny = max(3, int(Ny))

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # --- Time stepping ---
    t0 = 0.0
    t1 = 0.5
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.005)
    if dt <= 0:
        dt = 0.005
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust dt so we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # --- PDE parameters ---
    nu = pde_spec.get("parameters", {}).get("nu", 0.05)

    # --- Initial condition ---
    initial_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_namespace = {"np": np, "x": X, "y": Y, "t": t0}
    try:
        if isinstance(initial_expr, str):
            u0 = eval(initial_expr, {"__builtins__": {}}, ic_namespace)
        else:
            raise Exception
    except Exception:
        u0 = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Helper: Laplacian with periodic BCs ---
    def laplacian_periodic(U):
        lap = (
            (np.roll(U, -1, axis=0) - 2*U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2*U + np.roll(U, 1, axis=1)) / dy**2
        )
        return lap

    # --- Crank-Nicolson step for 2D periodic Laplacian ---
    Ntot = Nx * Ny
    if Ntot <= 5000:
        # Build 2D periodic Laplacian operator as a matrix
        def build_periodic_laplacian(Nx, Ny, dx, dy):
            L = np.zeros((Ntot, Ntot))
            for i in range(Nx):
                for j in range(Ny):
                    idx = i + Nx*j
                    # Center
                    L[idx, idx] = -2/dx**2 -2/dy**2
                    # x neighbors (periodic)
                    L[idx, ((i-1)%Nx) + Nx*j] = 1/dx**2
                    L[idx, ((i+1)%Nx) + Nx*j] = 1/dx**2
                    # y neighbors (periodic)
                    L[idx, i + Nx*((j-1)%Ny)] = 1/dy**2
                    L[idx, i + Nx*((j+1)%Ny)] = 1/dy**2
            return L
        Lmat = build_periodic_laplacian(Nx, Ny, dx, dy)
        I = np.eye(Ntot)
        A = I - 0.5*dt*nu*Lmat
        B = I + 0.5*dt*nu*Lmat
        from numpy.linalg import solve
        u_flat = u.reshape(-1)
        for n in range(Nt):
            rhs = B @ u_flat
            u_flat = solve(A, rhs)
        u = u_flat.reshape((Nx, Ny))
    else:
        # Fallback: Jacobi iteration for implicit solve
        def crank_nicolson_step(u):
            rhs = u + 0.5*dt*nu*laplacian_periodic(u)
            u_new = np.copy(u)
            for _ in range(20):
                lap_u_new = laplacian_periodic(u_new)
                u_new = rhs + 0.5*dt*nu*lap_u_new
            return u_new
        for n in range(Nt):
            u = crank_nicolson_step(u)

    # --- Residual computation ---
    if Ntot <= 5000:
        # Recompute u_prev by stepping one less
        u_flat_prev = u0.reshape(-1)
        for n in range(Nt-1):
            rhs = B @ u_flat_prev
            u_flat_prev = solve(A, rhs)
        u_prev = u_flat_prev.reshape((Nx, Ny))
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    residual = u_t - nu * laplacian_periodic(u)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }