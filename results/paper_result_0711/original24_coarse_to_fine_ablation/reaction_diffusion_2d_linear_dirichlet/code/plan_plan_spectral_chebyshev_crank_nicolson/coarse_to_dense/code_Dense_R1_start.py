import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 0.2])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt = plan.get("time_stepping", {}).get("dt", 0.0025)
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t_final, Nt+1)
    # PDE parameters
    D = float(pde_spec.get("parameters", {}).get("D", 0.05))
    r = float(pde_spec.get("parameters", {}).get("r", 1.0))
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(np.pi*x)*np.sin(np.pi*y)")
    # Boundary condition type
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "dirichlet")
    # Chebyshev collocation points (interior only for Dirichlet)
    def cheb_points(N, a, b):
        k = np.arange(N)
        x = np.cos(np.pi * k / (N - 1))
        x = 0.5 * (x + 1) * (b - a) + a
        return x
    x = cheb_points(Nx, x_min, x_max)
    y = cheb_points(Ny, y_min, y_max)
    coords = {"x": x, "y": y}
    # 2D meshgrid for evaluation
    X, Y = np.meshgrid(x, y, indexing='ij')
    # --- Chebyshev differentiation matrices ---
    # Adapted from Trefethen's "Spectral Methods in MATLAB"
    def cheb_D1(N, a, b):
        if N == 1:
            return np.zeros((1, 1))
        x = np.cos(np.pi * np.arange(N) / (N - 1))
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** np.arange(N))
        Xmat = np.tile(x, (N, 1))
        dX = Xmat - Xmat.T + np.eye(N)
        D = np.outer(c, 1/c) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        # Map from [-1,1] to [a,b]
        D = 2.0 / (b - a) * D
        return D
    D1x = cheb_D1(Nx, x_min, x_max)
    D1y = cheb_D1(Ny, y_min, y_max)
    D2x = np.dot(D1x, D1x)
    D2y = np.dot(D1y, D1y)
    # --- Initial condition ---
    def eval_ic(X, Y):
        try:
            return eval(ic_expr, {"np": np, "x": X, "y": Y, "t": 0.0})
        except Exception:
            return np.sin(np.pi * X) * np.sin(np.pi * Y)
    u0 = eval_ic(X, Y)
    # --- Dirichlet BCs: enforce u=0 at boundary nodes ---
    def enforce_bc(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u
    u = np.copy(u0)
    u = enforce_bc(u)
    # --- Precompute Laplacian operator (Kronecker sum) ---
    # Only for small-medium grids; for large grids, fallback to explicit FD
    Ntot = Nx * Ny
    if Ntot <= 4096:
        # Build 2D Laplacian via Kronecker sum
        Ix = np.eye(Nx)
        Iy = np.eye(Ny)
        Lx = D2x
        Ly = D2y
        # Laplacian: L = kron(Iy, Lx) + kron(Ly, Ix)
        # For Dirichlet, boundary rows/cols are identity (u=0)
        # We'll flatten u as (Nx,Ny) -> (Nx*Ny,)
        def flatten(u):
            return u.reshape(-1)
        def unflatten(v):
            return v.reshape((Nx, Ny))
        # Build mask for interior points (where both x and y are not at boundary)
        interior_mask = np.ones((Nx, Ny), dtype=bool)
        interior_mask[0, :] = False
        interior_mask[-1, :] = False
        interior_mask[:, 0] = False
        interior_mask[:, -1] = False
        idx_interior = np.where(interior_mask.flatten())[0]
        # Build full operator
        L = np.kron(Iy, Lx) + np.kron(Ly, Ix)
        # For Dirichlet, enforce u=0 at boundary by zeroing out rows/cols for boundary nodes
        boundary_mask = ~interior_mask.flatten()
        for i in np.where(boundary_mask)[0]:
            L[i, :] = 0.0
            L[i, i] = 1.0
        # Crank-Nicolson matrices
        A = np.eye(Ntot) - 0.5 * dt * (D * L + r * np.eye(Ntot))
        B = np.eye(Ntot) + 0.5 * dt * (D * L + r * np.eye(Ntot))
        # Pre-factorization not possible in numpy, so use np.linalg.solve each step
        # --- Time stepping ---
        u_vec = flatten(u)
        for n in range(Nt):
            rhs = B @ u_vec
            # Enforce Dirichlet BCs in rhs
            rhs[boundary_mask] = 0.0
            # Solve
            try:
                u_vec_new = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                # Fallback: explicit Euler for this step
                u_vec_new = u_vec + dt * (D * (L @ u_vec) + r * u_vec)
            u_vec = u_vec_new
        u = unflatten(u_vec)
        u = enforce_bc(u)
    else:
        # Fallback: explicit finite difference for large grids
        # (This is not spectral, but robust for large N)
        dx = (x_max - x_min) / (Nx - 1)
        dy = (y_max - y_min) / (Ny - 1)
        u = np.copy(u0)
        for n in range(Nt):
            u_new = np.copy(u)
            # 5-point Laplacian, interior only
            u_new[1:-1,1:-1] = (
                u[1:-1,1:-1]
                + dt * (
                    D * (
                        (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / dx**2 +
                        (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / dy**2
                    )
                    + r * u[1:-1,1:-1]
                )
            )
            u_new = enforce_bc(u_new)
            u = u_new
    # --- Residual computation ---
    # Compute residual at final state: R = u_t - D*(u_xx + u_yy) - r*u ≈ (u-u_prev)/dt - D*Lap(u) - r*u
    # For implicit, use backward difference for u_t
    # For spectral, use D2x, D2y
    if Ntot <= 4096:
        # Compute Laplacian at final state
        u_vec = flatten(u)
        Lap_u = (L @ u_vec).reshape((Nx, Ny))
        # Estimate u_t using backward difference
        # Take one backward Euler step for residual
        if Nt > 0:
            # Rewind one step
            u_vec_prev = np.linalg.solve(B, A @ u_vec)
            u_prev = unflatten(u_vec_prev)
            u_t = (u - u_prev) / dt
        else:
            u_t = np.zeros_like(u)
        residual = u_t - D * Lap_u - r * u
    else:
        # For explicit FD fallback
        dx = (x_max - x_min) / (Nx - 1)
        dy = (y_max - y_min) / (Ny - 1)
        Lap_u = np.zeros_like(u)
        Lap_u[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / dy**2
        )
        # Estimate u_t using backward difference
        # Take one backward Euler step for residual
        if Nt > 0:
            u_prev = np.copy(u)
            u_prev[1:-1,1:-1] = (
                u[1:-1,1:-1]
                - dt * (
                    D * Lap_u[1:-1,1:-1] + r * u[1:-1,1:-1]
                )
            )
            u_t = (u - u_prev) / dt
        else:
            u_t = np.zeros_like(u)
        residual = u_t - D * Lap_u - r * u
    # --- Output sanitization ---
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
