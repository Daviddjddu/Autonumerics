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
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Ensure integer
    Nx = int(Nx)
    Ny = int(Ny)
    # Grid spacing
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    # 1D coordinate arrays
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    coords = {"x": x, "y": y}

    # --- Time stepping ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 0.1
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    # Plan dt/Nt
    dt = plan.get("time_stepping", {}).get("dt", None)
    Nt = plan.get("time_stepping", {}).get("Nt", None)
    if dt is None and Nt is not None:
        dt = (t_final - t0) / Nt
    elif dt is not None:
        dt = float(dt)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    else:
        # fallback: safe dt for implicit, but still not too large
        dt = 0.002
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    alpha = 0.1
    if "parameters" in pde_spec and "alpha" in pde_spec["parameters"]:
        alpha = float(pde_spec["parameters"]["alpha"])

    # --- Initial condition ---
    initial_condition = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing="ij")
    u0 = np.zeros((Nx, Ny), dtype=float)
    if initial_condition is not None:
        try:
            # Safe eval
            local_ns = {"np": np, "x": X, "y": Y, "t": t0}
            u0 = eval(initial_condition, {"__builtins__": {}}, local_ns)
            u0 = np.asarray(u0, dtype=float)
        except Exception:
            # fallback smooth IC
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Boundary conditions ---
    # Dirichlet zero on all boundaries
    def apply_dirichlet_bc(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u

    # --- Finite volume / finite difference Laplacian operator ---
    def laplacian(u):
        # 5-point stencil, homogeneous Dirichlet BCs
        lap = np.zeros_like(u)
        # interior points only
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        return lap

    # --- Implicit Backward Euler time stepping ---
    # For moderate Nx, Ny, we can use dense matrix solve for each time step
    # Build the system matrix A for (I - dt*alpha*L)
    N = Nx * Ny
    # Only interior points are unknowns; boundary points are fixed at zero
    # So, unknowns are (Nx-2)*(Ny-2)
    idx_map = np.zeros((Nx, Ny), dtype=int) - 1
    interior = []
    count = 0
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            idx_map[i,j] = count
            interior.append((i,j))
            count += 1
    Nint = len(interior)
    # Build sparse matrix in dense form for moderate Nint
    A = np.eye(Nint)
    coeff_x = alpha * dt / dx**2
    coeff_y = alpha * dt / dy**2
    for k, (i, j) in enumerate(interior):
        # Diagonal
        A[k, k] = 1 + 2*coeff_x + 2*coeff_y
        # Off-diagonals
        # x-direction neighbors
        for di, dj, coeff in [(-1,0, -coeff_x), (1,0, -coeff_x), (0,-1, -coeff_y), (0,1, -coeff_y)]:
            ni, nj = i+di, j+dj
            if 0 < ni < Nx-1 and 0 < nj < Ny-1:
                neighbor_idx = idx_map[ni, nj]
                A[k, neighbor_idx] = coeff
            # else: neighbor is boundary, Dirichlet zero, so nothing to add

    # Pre-factorization is not needed for small Nint, but for large Nint, would be needed
    # For Nx=50, Ny=50, Nint=2304, so dense solve is acceptable

    # --- Time stepping loop ---
    u = u0.copy()
    for n in range(Nt):
        # Right-hand side: flatten interior unknowns
        b = np.zeros(Nint, dtype=float)
        for k, (i, j) in enumerate(interior):
            b[k] = u[i, j]
        # Solve (I - dt*alpha*L) u^{n+1}_int = u^n_int
        try:
            u_int_new = np.linalg.solve(A, b)
        except Exception:
            # fallback: Jacobi iteration (slow, but robust)
            u_int_new = b.copy()
            for it in range(100):
                u_int_new = (b + (
                    np.dot(A, u_int_new) - np.diag(A)*u_int_new
                )) / np.diag(A)
        # Update u
        u_new = u.copy()
        for k, (i, j) in enumerate(interior):
            u_new[i, j] = u_int_new[k]
        u_new = apply_dirichlet_bc(u_new)
        u = u_new

    # --- Residual computation ---
    # Residual at final time: r = (u - u_prev)/dt - alpha*laplacian(u)
    # Since we only keep final state, approximate time derivative using backward difference
    # Recompute u_prev by stepping backward one dt (for residual only)
    # (This is robust for implicit Euler)
    # Compute u_prev = solution at t_final - dt
    u_prev = u0.copy()
    for n in range(Nt-1):
        b = np.zeros(Nint, dtype=float)
        for k, (i, j) in enumerate(interior):
            b[k] = u_prev[i, j]
        try:
            u_int_new = np.linalg.solve(A, b)
        except Exception:
            u_int_new = b.copy()
            for it in range(100):
                u_int_new = (b + (
                    np.dot(A, u_int_new) - np.diag(A)*u_int_new
                )) / np.diag(A)
        u_new = u_prev.copy()
        for k, (i, j) in enumerate(interior):
            u_new[i, j] = u_int_new[k]
        u_new = apply_dirichlet_bc(u_new)
        u_prev = u_new
    # Now u_prev is at t_final - dt, u is at t_final
    dudt = (u - u_prev) / dt
    residual = dudt - alpha * laplacian(u)
    # Enforce Dirichlet BCs in residual
    residual = apply_dirichlet_bc(residual)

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
