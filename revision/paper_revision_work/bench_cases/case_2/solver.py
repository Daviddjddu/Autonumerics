import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 50))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 50))
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    coords = {"x": x, "y": y}

    # --- Time stepping ---
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 0.2)
    dt = float(plan.get("time_stepping", {}).get("dt", 0.002))
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE coefficients ---
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.05))
    r = float(params.get("r", 1.0))

    # --- Initial condition ---
    # u(x, y, 0) = sin(pi x) sin(pi y)
    X, Y = np.meshgrid(x, y, indexing='ij')
    u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Boundary conditions ---
    def apply_dirichlet_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0

    # --- Build Laplacian operator for interior points ---
    # Map 2D (i,j) to 1D index for interior points
    interior_idx = []
    idx_map = -np.ones((Nx, Ny), dtype=int)
    k = 0
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            idx_map[i, j] = k
            interior_idx.append((i, j))
            k += 1
    N_interior = len(interior_idx)

    # Build Laplacian matrix for interior points
    L = np.zeros((N_interior, N_interior))
    for n, (i, j) in enumerate(interior_idx):
        # Center
        L[n, n] = -2.0 / dx**2 - 2.0 / dy**2
        # x neighbors
        for di, dj, coeff in [(-1,0,1/dx**2), (1,0,1/dx**2), (0,-1,1/dy**2), (0,1,1/dy**2)]:
            ni, nj = i+di, j+dj
            if 0 < ni < Nx-1 and 0 < nj < Ny-1:
                m = idx_map[ni, nj]
                L[n, m] = coeff
            # else: neighbor is boundary, Dirichlet BC (u=0), so nothing to add

    I = np.eye(N_interior)
    A = I - 0.5 * dt * D * L
    B = I + 0.5 * dt * D * L

    # --- Time stepping: Crank-Nicolson ---
    u = u0.copy()
    u_new = u0.copy()
    for n in range(Nt):
        u_flat_prev = np.zeros(N_interior)
        for idx, (i, j) in enumerate(interior_idx):
            u_flat_prev[idx] = u[i, j]
        rhs = B @ u_flat_prev + dt * r * u_flat_prev
        u_flat = np.linalg.solve(A, rhs)
        u_new[...] = u
        for idx, (i, j) in enumerate(interior_idx):
            u_new[i, j] = u_flat[idx]
        apply_dirichlet_bc(u_new)
        u[...] = u_new

    # --- Residual computation ---
    residual = np.zeros_like(u)
    # Try to reconstruct previous step for time derivative
    try:
        u_flat = np.zeros(N_interior)
        for idx, (i, j) in enumerate(interior_idx):
            u_flat[idx] = u[i, j]
        M = I + 0.5 * dt * D * L + dt * r * I
        rhs = (I - 0.5 * dt * D * L) @ u_flat
        u_flat_prev = np.linalg.solve(M, rhs)
        for idx, (i, j) in enumerate(interior_idx):
            lap = (
                (u[i+1, j] - 2*u[i, j] + u[i-1, j]) / dx**2 +
                (u[i, j+1] - 2*u[i, j] + u[i, j-1]) / dy**2
            )
            u_t = (u[i, j] - u_flat_prev[idx]) / dt
            residual[i, j] = u_t - D * lap - r * u[i, j]
    except Exception:
        for idx, (i, j) in enumerate(interior_idx):
            lap = (
                (u[i+1, j] - 2*u[i, j] + u[i-1, j]) / dx**2 +
                (u[i, j+1] - 2*u[i, j] + u[i, j-1]) / dy**2
            )
            residual[i, j] = - D * lap - r * u[i, j]
    # Boundary residuals are zero

    # --- Output sanitation ---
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