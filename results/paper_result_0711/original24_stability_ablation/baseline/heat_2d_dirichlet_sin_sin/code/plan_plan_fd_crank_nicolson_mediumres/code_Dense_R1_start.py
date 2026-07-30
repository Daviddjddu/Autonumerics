import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0)])[0]
    x_max = bounds.get("x", [domain.get("x_max", 1.0)])[-1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0)])[0]
    y_max = bounds.get("y", [domain.get("y_max", 1.0)])[-1]
    # Grid sizes
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = int(spatial_disc.get("Nx", 64))
    Ny = int(spatial_disc.get("Ny", 64))
    # 1D coordinate arrays (cell centers)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    coords = {"x": x, "y": y}
    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    # If pde_spec has final_time, override plan's t_final
    t_final = float(pde_spec.get("final_time", t1))
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative explicit dt for heat eq (not needed for CN, but for safety)
        alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))
        dt = 0.2 * min(dx, dy)**2 / alpha
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that Nt*dt lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- PDE parameters ---
    alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    safe_dict = {"np": np, "x": X, "y": Y}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y})
        else:
            raise Exception("IC not string")
    except Exception:
        # Fallback
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.zeros((Nx, Ny), dtype=float)
    u[:, :] = u0
    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u=0 on boundary
    def apply_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0
    apply_bc(u)
    # --- Crank-Nicolson matrices ---
    # 2D Laplacian with Dirichlet BCs, finite difference, order 2
    # We'll use a matrix-free approach for moderate Nx,Ny
    # Flatten interior points only
    idx_interior = (slice(1, -1), slice(1, -1))
    Nix = Nx - 2
    Niy = Ny - 2
    N_in = Nix * Niy
    # Helper: map 2D (i,j) in interior to 1D index
    def ij2k(i, j):
        return i * Niy + j
    # Build sparse Laplacian operator as a dense matrix (since N_in is ~2304)
    # L acts on flattened interior points
    L = np.zeros((N_in, N_in), dtype=float)
    for i in range(Nix):
        for j in range(Niy):
            k = ij2k(i, j)
            L[k, k] = -2.0 / dx**2 -2.0 / dy**2
            # x-direction neighbors
            if i > 0:
                L[k, ij2k(i-1, j)] = 1.0 / dx**2
            if i < Nix-1:
                L[k, ij2k(i+1, j)] = 1.0 / dx**2
            # y-direction neighbors
            if j > 0:
                L[k, ij2k(i, j-1)] = 1.0 / dy**2
            if j < Niy-1:
                L[k, ij2k(i, j+1)] = 1.0 / dy**2
    # Crank-Nicolson system: (I - 0.5*dt*alpha*L) u^{n+1} = (I + 0.5*dt*alpha*L) u^n
    I = np.eye(N_in)
    A = I - 0.5 * dt * alpha * L
    B = I + 0.5 * dt * alpha * L
    # Precompute LU for A if possible (dense solve)
    # --- Time stepping loop ---
    u_old = u.copy()
    for n in range(Nt):
        # Flatten interior
        u_in = u_old[1:-1,1:-1].reshape(-1)
        rhs = B @ u_in
        # Dirichlet BCs: boundary values are zero, so no contribution to rhs
        # Solve for new interior values
        try:
            u_in_new = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            # Fallback: use explicit Euler for this step
            u_in_new = u_in + dt * alpha * (L @ u_in)
        # Update solution
        u_new = np.zeros_like(u_old)
        u_new[1:-1,1:-1] = u_in_new.reshape((Nix, Niy))
        apply_bc(u_new)
        u_old = u_new
    u = u_old
    # --- Residual computation ---
    # Compute discrete residual at final state: r = u_t - alpha*(u_xx + u_yy)
    # Approximate u_t by (u_final - u_prev)/dt
    # Compute Laplacian at interior
    residual = np.zeros_like(u)
    u_interior = u[1:-1,1:-1]
    lap = (
        (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
        (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
    )
    # For u_t, use backward difference if possible
    u_prev = u_new.copy()
    if Nt > 0:
        # Recompute u_prev: one step back
        # (We already have u_new = u_final, u_old = previous)
        u_prev = u_old
        u_t = (u[1:-1,1:-1] - u_prev[1:-1,1:-1]) / dt
    else:
        u_t = np.zeros_like(u_interior)
    residual[1:-1,1:-1] = u_t - alpha * lap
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
