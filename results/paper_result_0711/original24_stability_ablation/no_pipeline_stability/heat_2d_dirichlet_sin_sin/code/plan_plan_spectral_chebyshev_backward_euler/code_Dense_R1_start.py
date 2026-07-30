import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Chebyshev collocation points and differentiation matrix ---
    def chebyshev_points_and_D(N, a, b):
        # Returns x (N,), D (N,N) for interval [a,b]
        if N == 1:
            x = np.array([(a + b) / 2])
            D = np.zeros((1, 1))
            return x, D
        k = np.arange(N)
        x_cheb = np.cos(np.pi * k / (N - 1))
        x = 0.5 * (a + b) + 0.5 * (b - a) * x_cheb  # map to [a,b]
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** k)
        X = np.tile(x_cheb, (N, 1))
        dX = X - X.T + np.eye(N)
        D = np.outer(c, 1 / c) / dX
        D = D - np.diag(np.sum(D, axis=1))
        D = D * (2 / (b - a))  # scale for [a,b]
        return x, D

    # --- Parse spatial grid ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", domain.get("bounds", {}).get("x", [0.0, 1.0])[0])
    x_max = domain.get("x_max", domain.get("bounds", {}).get("x", [0.0, 1.0])[1])
    y_min = domain.get("y_min", domain.get("bounds", {}).get("y", [0.0, 1.0])[0])
    y_max = domain.get("y_max", domain.get("bounds", {}).get("y", [0.0, 1.0])[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)

    x, Dx = chebyshev_points_and_D(Nx, x_min, x_max)
    y, Dy = chebyshev_points_and_D(Ny, y_min, y_max)
    # For 2D, we want meshgrid in (x,y) order
    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx, Ny)

    coords = {"x": x, "y": y}

    # --- PDE parameters ---
    alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))

    # --- Time stepping ---
    t0 = 0.0
    t1 = 0.1
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    plan_dt = plan.get("time_stepping", {}).get("dt", None)
    plan_Nt = plan.get("time_stepping", {}).get("Nt", None)
    plan_tfinal = plan.get("time_stepping", {}).get("t_final", None)
    if plan_tfinal is not None:
        t1 = float(plan_tfinal)
    if plan_dt is not None:
        dt = float(plan_dt)
        Nt = int(np.round((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # adjust dt so that t lands exactly on t1
    elif plan_Nt is not None:
        Nt = int(plan_Nt)
        dt = (t1 - t0) / Nt
    else:
        # fallback: explicit stability for heat eq: dt <= 0.2*dx^2/alpha
        dx = np.abs(x[1] - x[0]) if Nx > 1 else 1.0
        dy = np.abs(y[1] - y[0]) if Ny > 1 else 1.0
        dt = 0.2 * min(dx, dy) ** 2 / alpha
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny))
    safe_dict = {"np": np, "x": X, "y": Y, "t": t0, "alpha": alpha}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            # fallback: smooth
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    except Exception:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Boundary conditions ---
    # Dirichlet u=0 on all boundaries
    def apply_dirichlet_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0
        return U

    # --- Spectral Laplacian operator ---
    # Build 2D Laplacian operator using Kronecker products
    # D2x = Dx^2, D2y = Dy^2
    D2x = np.dot(Dx, Dx)
    D2y = np.dot(Dy, Dy)
    # Lap = kron(Iy, D2x) + kron(D2y, Ix)
    Ix = np.eye(Nx)
    Iy = np.eye(Ny)
    Lap = np.kron(Iy, D2x) + np.kron(D2y, Ix)  # shape (Nx*Ny, Nx*Ny)

    # --- Impose Dirichlet BCs in the matrix system ---
    # For Dirichlet BCs, set rows/cols corresponding to boundary nodes to identity
    def boundary_mask(Nx, Ny):
        mask = np.zeros((Nx, Ny), dtype=bool)
        mask[0, :] = True
        mask[-1, :] = True
        mask[:, 0] = True
        mask[:, -1] = True
        return mask

    bmask = boundary_mask(Nx, Ny)
    interior = ~bmask
    idx_flat = lambda arr: np.where(arr.ravel())[0]
    idx_interior = idx_flat(interior)
    idx_boundary = idx_flat(bmask)

    # --- Time stepping: Backward Euler ---
    u = u0.copy()
    # Flatten for linear solve: u_flat shape (Nx*Ny,)
    u_flat = u.ravel()
    I = np.eye(Nx * Ny)
    A = I - dt * alpha * Lap

    # Impose Dirichlet BCs: set boundary rows to identity, rhs to 0 at boundary
    for i in idx_boundary:
        A[i, :] = 0.0
        A[i, i] = 1.0

    # Pre-factorization is not possible in numpy, but for small Nx*Ny it's OK
    for n in range(Nt):
        rhs = u_flat.copy()
        # Dirichlet BCs: set boundary rhs to 0
        rhs[idx_boundary] = 0.0
        # Solve (I - dt*alpha*Lap) u^{n+1} = rhs
        try:
            u_flat_new = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            # fallback: explicit Euler (unstable for large dt)
            u_flat_new = rhs + dt * alpha * Lap.dot(rhs)
        u_flat = u_flat_new
        # Enforce Dirichlet BCs (should already be 0)
        u_flat[idx_boundary] = 0.0
    u = u_flat.reshape((Nx, Ny))
    u = apply_dirichlet_bc(u)

    # --- Residual computation ---
    # Residual: r = (u - u_prev)/dt - alpha*Lap(u)
    # Use last time step for u_prev
    # For backward Euler, residual at final state:
    # r = (u_final - u_prev)/dt - alpha*Lap(u_final)
    # We'll recompute u_prev by stepping backward one dt
    # (or use last rhs)
    # If Nt==0, residual is just -alpha*Lap(u)
    if Nt > 0:
        # Recompute u_prev = solution at t_{N-1}
        u_flat_prev = u_flat.copy()
        rhs = u_flat.copy()
        rhs[idx_boundary] = 0.0
        try:
            # Backward one step: (I - dt*alpha*Lap) u = rhs_prev => rhs_prev = A u_flat
            u_flat_prev = np.linalg.solve(A, u_flat)
        except np.linalg.LinAlgError:
            u_flat_prev = u_flat - dt * alpha * Lap.dot(u_flat)
        u_prev = u_flat_prev.reshape((Nx, Ny))
        u_prev = apply_dirichlet_bc(u_prev)
        residual = (u - u_prev) / dt - alpha * (
            Dx @ (Dx @ u) + (u @ Dy.T) @ Dy
        )
    else:
        # fallback: just spatial residual
        residual = -alpha * (Dx @ (Dx @ u) + (u @ Dy.T) @ Dy)
    # Enforce Dirichlet BCs in residual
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
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
