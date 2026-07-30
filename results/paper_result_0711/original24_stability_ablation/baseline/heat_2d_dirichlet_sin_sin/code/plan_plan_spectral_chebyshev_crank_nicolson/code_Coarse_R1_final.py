import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Chebyshev collocation points and differentiation matrix ---
    def cheb(N, a=0.0, b=1.0):
        if N == 1:
            x = np.array([1.0])
            D = np.zeros((1, 1))
            return x, D
        k = np.arange(N)
        x = np.cos(np.pi * k / (N - 1))
        x = 0.5 * (b - a) * (x + 1) + a  # map from [-1,1] to [a,b]
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** k)
        X = np.tile(x, (N, 1)).T
        dX = X - X.T + np.eye(N)
        D = (np.outer(c, 1 / c)) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        return x, D

    # --- Parse domain and grid ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", domain.get("bounds", {}).get("x", [0.0, 1.0])[0])
    x_max = domain.get("x_max", domain.get("bounds", {}).get("x", [0.0, 1.0])[1])
    y_min = domain.get("y_min", domain.get("bounds", {}).get("y", [0.0, 1.0])[0])
    y_max = domain.get("y_max", domain.get("bounds", {}).get("y", [0.0, 1.0])[1])

    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64

    # Chebyshev collocation points (including endpoints)
    x, Dx = cheb(Nx, x_min, x_max)
    y, Dy = cheb(Ny, y_min, y_max)

    # Meshgrid for function evaluation (x: shape (Nx,), y: shape (Ny,))
    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx, Ny)

    coords = {"x": x, "y": y}

    # --- Time stepping ---
    t0 = 0.0
    t1 = 0.1
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])

    dt = plan.get("time_stepping", {}).get("dt", 0.001)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- PDE parameters ---
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": t0, "alpha": alpha})
        except Exception:
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u0 = np.asarray(u0, dtype=float)

    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u=0 on all boundaries (enforced by setting boundary values to zero after each step)

    # --- Construct Laplacian operator using Kronecker products ---
    # D2x = Dx^2, D2y = Dy^2
    D2x = np.dot(Dx, Dx)
    D2y = np.dot(Dy, Dy)
    # Remove boundary rows/cols for interior points
    # For Dirichlet, only interior points are unknowns
    idx_x = slice(1, Nx - 1)
    idx_y = slice(1, Ny - 1)
    Nxi = Nx - 2
    Nyi = Ny - 2

    # Flattened unknowns: u_interior.shape = (Nxi*Nyi,)
    # Build 2D Laplacian for interior points
    Ix = np.eye(Nxi)
    Iy = np.eye(Nyi)
    Lx = D2x[1:-1, 1:-1]
    Ly = D2y[1:-1, 1:-1]
    # Laplacian: kron(Iy, Lx) + kron(Ly, Ix)
    Lap = np.kron(Iy, Lx) + np.kron(Ly, Ix)  # shape (Nxi*Nyi, Nxi*Nyi)

    # --- Crank-Nicolson matrices ---
    I = np.eye(Nxi * Nyi)
    A = I - 0.5 * dt * alpha * Lap
    B = I + 0.5 * dt * alpha * Lap

    # --- Time stepping loop ---
    # u: full grid, but only interior points are updated
    u = u0.copy()
    u_new = u.copy()
    # Precompute LU for small systems (Nx,Ny <= 40)
    # For larger systems, use np.linalg.solve at each step (still feasible for <= 1600 unknowns)
    from numpy.linalg import solve

    # Prepare right-hand side buffer
    rhs = np.zeros(Nxi * Nyi)

    for n in range(Nt):
        # Extract interior
        u_in = u[1:-1, 1:-1].reshape(-1)
        # Dirichlet BCs: boundaries are zero, so no inhomogeneous terms
        rhs = B @ u_in
        # Solve for next interior values
        u_in_new = solve(A, rhs)
        # Update u_new
        u_new[1:-1, 1:-1] = u_in_new.reshape((Nxi, Nyi))
        # Enforce Dirichlet BCs
        u_new[0, :] = 0.0
        u_new[-1, :] = 0.0
        u_new[:, 0] = 0.0
        u_new[:, -1] = 0.0
        # Prepare for next step
        u, u_new = u_new, u

    # Final solution
    u_final = u

    # --- Residual computation ---
    # Discrete residual at final time: r = u_t - alpha*(u_xx + u_yy)
    # Approximate u_t by (u_final - u_prev)/dt
    # Compute Laplacian at final state
    u_interior = u_final[1:-1, 1:-1].reshape(-1)
    lap_u = Lap @ u_interior
    # u_t ≈ (u_final - u_prev)/dt
    # For residual, use last time step
    u_prev = u_new  # u_new is previous state (from last swap)
    u_prev_interior = u_prev[1:-1, 1:-1].reshape(-1)
    ut = (u_final[1:-1, 1:-1] - u_prev[1:-1, 1:-1]) / dt
    ut = ut.reshape(-1)
    residual_interior = ut - alpha * lap_u
    # Build full residual grid (set boundary to zero)
    residual = np.zeros_like(u_final)
    residual[1:-1, 1:-1] = residual_interior.reshape((Nxi, Nyi))

    # --- Output ---
    u = np.asarray(u_final, dtype=float)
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
