import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Chebyshev collocation points and differentiation matrix ---
    def cheb(N, a=0.0, b=1.0):
        if N == 1:
            x = np.array([1.0])
            D = np.zeros((1, 1))
            return x, D
        k = np.arange(0, N)
        x = np.cos(np.pi * k / (N - 1))
        x = 0.5 * (x + 1) * (b - a) + a  # map from [-1,1] to [a,b]
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** k)
        X = np.tile(x, (N, 1)).T
        dX = X - X.T + np.eye(N)
        D = np.outer(c, 1 / c) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        return x, D

    # --- Parse domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    spatial = plan.get("spatial_discretization", {})
    Nx = spatial.get("Nx", 32)
    Ny = spatial.get("Ny", 32)

    # Chebyshev collocation points (from boundary to boundary)
    x, Dx = cheb(Nx, x_min, x_max)
    y, Dy = cheb(Ny, y_min, y_max)
    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx, Ny)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.05))
    r = float(params.get("r", 1.0))

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 0.2])
    t0, t1 = float(t_span[0]), float(t_span[1])
    time_stepping = plan.get("time_stepping", {})
    dt = float(time_stepping.get("dt", 0.002))
    t_final = float(pde_spec.get("final_time", t1))
    # Enforce explicit t_span/final_time from pde_spec
    t_final = t1
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": X, "y": Y}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y})
        else:
            raise Exception
    except Exception:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    u = np.array(u0, dtype=float)

    # --- Dirichlet BC mask ---
    # Chebyshev collocation includes endpoints, so boundaries are at i=0,-1 and j=0,-1
    def apply_dirichlet(u, val=0.0):
        u[0, :] = val
        u[-1, :] = val
        u[:, 0] = val
        u[:, -1] = val
        return u

    u = apply_dirichlet(u, val=0.0)

    # --- Construct Laplacian operator ---
    # 2D Laplacian: L = D_xx + D_yy, Kronecker sum
    # For backward Euler: (I - dt*D*L - dt*r*I) u^{n+1} = u^n
    # Only interior points are unknowns; boundary points are fixed (u=0)
    # So, we solve for interior only

    # Indices for interior points
    interior_x = np.arange(1, Nx - 1)
    interior_y = np.arange(1, Ny - 1)
    Nxi = len(interior_x)
    Nyi = len(interior_y)
    N_interior = Nxi * Nyi

    # Flattened index mapping: (i,j) -> k = i*Nyi + j
    # Build 1D operators for interior
    Dx2 = np.dot(Dx, Dx)
    Dy2 = np.dot(Dy, Dy)
    Dx2i = Dx2[np.ix_(interior_x, interior_x)]  # (Nxi,Nxi)
    Dy2i = Dy2[np.ix_(interior_y, interior_y)]  # (Nyi,Nyi)
    Ix = np.eye(Nxi)
    Iy = np.eye(Nyi)

    # Kronecker sum for Laplacian on interior
    L = np.kron(Iy, Dx2i) + np.kron(Dy2i, Ix)  # shape (N_interior, N_interior)

    # System matrix for backward Euler
    A = np.eye(N_interior) - dt * D * L - dt * r * np.eye(N_interior)

    # Precompute LU for small systems (N_interior <= 4096)
    # For larger, fallback to explicit (but here N_interior=900, so OK)
    # --- Time stepping loop ---
    u_old = u.copy()
    for n in range(Nt):
        # Extract interior values as 1D vector
        u_in = u_old[1:-1, 1:-1].reshape(N_interior)

        # Right-hand side: previous interior values
        rhs = u_in.copy()

        # No source term; Dirichlet BCs are zero, so no boundary forcing

        # Solve linear system
        try:
            u_new_in = np.linalg.solve(A, rhs)
        except Exception:
            # Fallback: explicit Euler (unstable for large dt)
            u_new_in = rhs + dt * (D * (L @ rhs) + r * rhs)

        # Update u
        u_new = u_old.copy()
        u_new[1:-1, 1:-1] = u_new_in.reshape((Nxi, Nyi))
        u_new = apply_dirichlet(u_new, val=0.0)

        u_old = u_new

    u = u_old

    # --- Residual computation ---
    # Residual: R = (u - u_prev)/dt - D*(u_xx + u_yy) - r*u
    # Use last time step for time derivative
    # Compute Laplacian at final u
    def laplacian_cheb_2d(u, Dx, Dy):
        # u: (Nx,Ny)
        u_xx = Dx @ u
        u_xx = u_xx @ np.eye(Ny)
        u_xx = u_xx
        u_yy = u @ Dy.T
        u_yy = np.eye(Nx) @ u_yy
        u_yy = u_yy
        return u_xx + u_yy

    # For interior points, compute Laplacian
    u_prev = u0.copy()
    for n in range(Nt):
        u_in = u_prev[1:-1, 1:-1].reshape(N_interior)
        rhs = u_in.copy()
        try:
            u_new_in = np.linalg.solve(A, rhs)
        except Exception:
            u_new_in = rhs + dt * (D * (L @ rhs) + r * rhs)
        u_new = u_prev.copy()
        u_new[1:-1, 1:-1] = u_new_in.reshape((Nxi, Nyi))
        u_new = apply_dirichlet(u_new, val=0.0)
        u_prev = u_new
    # Now u_prev is the previous step, u is the final

    # Compute residual at final time
    # Time derivative: (u - u_prev)/dt
    dudt = (u - u_prev) / dt
    # Laplacian
    u_xx = Dx @ u
    u_xx = u_xx
    u_yy = u @ Dy.T
    u_yy = u_yy
    lap_u = u_xx + u_yy
    residual = dudt - D * lap_u - r * u

    # Enforce Dirichlet BCs in residual
    residual = apply_dirichlet(residual, val=0.0)

    # --- Output ---
    coords = {"x": x, "y": y}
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
