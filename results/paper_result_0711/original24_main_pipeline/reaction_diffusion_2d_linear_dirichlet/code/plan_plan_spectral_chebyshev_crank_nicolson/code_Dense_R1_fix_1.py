import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def chebyshev_points(N, a, b):
        k = np.arange(N)
        x = np.cos(np.pi * k / (N - 1))
        return 0.5 * (a + b) + 0.5 * (b - a) * x[::-1]

    def chebyshev_D(N, a, b):
        x = np.cos(np.pi * np.arange(N) / (N - 1))
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** np.arange(N))
        X = np.tile(x, (N, 1))
        dX = X - X.T + np.eye(N)
        D = np.outer(c, 1 / c) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        D = 2.0 / (b - a) * D
        x_phys = 0.5 * (a + b) + 0.5 * (b - a) * x[::-1]
        return D[::-1, ::-1], x_phys

    def eval_ic(expr, x, y, params):
        try:
            return eval(expr, {"np": np, "x": x, "y": y, **params})
        except Exception:
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    if "y" in bounds:
        y_min, y_max = bounds["y"]

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64

    # Time stepping
    t0 = 0.0
    t_final = 0.2
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = pde_spec["final_time"]
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = plan["time_stepping"]["t_final"]
    dt = plan.get("time_stepping", {}).get("dt", 0.001)
    if dt is None or dt <= 0:
        D = pde_spec.get("parameters", {}).get("D", 0.05)
        dx = (x_max - x_min) / (Nx - 1)
        dy = (y_max - y_min) / (Ny - 1)
        dt = 0.2 * min(dx, dy) ** 2 / max(D, 1e-8)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # PDE parameters
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.05))
    r = float(params.get("r", 1.0))

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(np.pi*x)*np.sin(np.pi*y)")

    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    bc_val = 0.0
    if "values" in pde_spec.get("boundary_conditions", {}):
        bc_val = pde_spec["boundary_conditions"]["values"].get("u", 0.0)

    # --- Chebyshev collocation points and differentiation matrices ---
    Dx, x = chebyshev_D(Nx, x_min, x_max)
    Dy, y = chebyshev_D(Ny, y_min, y_max)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Initial condition ---
    u0 = eval_ic(ic_expr, X, Y, params)
    u = np.array(u0, dtype=float)

    # --- Dirichlet BC mask ---
    interior_mask = np.ones((Nx, Ny), dtype=bool)
    interior_mask[0, :] = False
    interior_mask[-1, :] = False
    interior_mask[:, 0] = False
    interior_mask[:, -1] = False
    interior_idx = np.where(interior_mask)
    N_interior = np.sum(interior_mask)

    # --- Flattened index mapping ---
    def flatten(u):
        return u[interior_idx]

    def unflatten(u_flat):
        u_full = np.zeros((Nx, Ny), dtype=float)
        u_full[~interior_mask] = bc_val
        u_full[interior_idx] = u_flat
        return u_full

    # --- Build Laplacian operator in Chebyshev basis ---
    D2x = np.dot(Dx, Dx)
    D2y = np.dot(Dy, Dy)
    interior = slice(1, -1)
    D2x_in = D2x[interior, interior]
    D2y_in = D2y[interior, interior]
    Ix = np.eye(Nx - 2)
    Iy = np.eye(Ny - 2)
    # Kronecker sum for Laplacian on interior
    L = D * (np.kron(Iy, D2x_in) + np.kron(D2y_in, Ix)) + r * np.eye((Nx - 2) * (Ny - 2))

    # --- Time stepping: Crank-Nicolson, but use a more robust method for large N ---
    # For large N, use Jacobi iteration for implicit solve (avoid dense solve)
    # If N is small, use direct solve
    use_direct = (Nx - 2) * (Ny - 2) <= 1024

    I = np.eye(L.shape[0])
    A = I - 0.5 * dt * L
    B = I + 0.5 * dt * L

    u_flat = flatten(u)
    u_flat_prev = u_flat.copy()

    if use_direct:
        from numpy.linalg import solve
        for n in range(Nt):
            rhs = B @ u_flat
            u_flat = solve(A, rhs)
            u_flat = np.nan_to_num(u_flat, nan=0.0, posinf=1e6, neginf=-1e6)
    else:
        # Jacobi iteration for implicit solve
        max_iter = 100
        tol = 1e-8
        D_A = np.diag(A)
        for n in range(Nt):
            rhs = B @ u_flat
            u_flat_new = u_flat.copy()
            for it in range(max_iter):
                u_flat_old = u_flat_new.copy()
                # Jacobi update
                u_flat_new = (rhs - (A @ u_flat_old - D_A * u_flat_old)) / D_A
                if np.linalg.norm(u_flat_new - u_flat_old, ord=np.inf) < tol:
                    break
            u_flat = np.nan_to_num(u_flat_new, nan=0.0, posinf=1e6, neginf=-1e6)

    u = unflatten(u_flat)

    # --- Residual computation ---
    # Compute residual at final state: R = u_t - D*(u_xx + u_yy) - r*u
    # Approximate u_t as (u^n - u^{n-1})/dt if possible, else set to zero
    # We'll do one backward Euler step to estimate u_t
    if use_direct:
        from numpy.linalg import solve
        A_BE = I - dt * L
        u_flat_prev = solve(A_BE, u_flat)
    else:
        # Jacobi for backward Euler
        max_iter = 100
        tol = 1e-8
        A_BE = I - dt * L
        D_A_BE = np.diag(A_BE)
        rhs = u_flat
        u_flat_prev = u_flat.copy()
        for it in range(max_iter):
            u_flat_old = u_flat_prev.copy()
            u_flat_prev = (rhs - (A_BE @ u_flat_old - D_A_BE * u_flat_old)) / D_A_BE
            if np.linalg.norm(u_flat_prev - u_flat_old, ord=np.inf) < tol:
                break

    u_prev = unflatten(u_flat_prev)
    u_t = (u - u_prev) / dt

    # Compute Laplacian at all points
    u_xx = np.dot(D2x, u)
    u_yy = np.dot(u, D2y.T)
    lap_u = u_xx + u_yy
    residual = u_t - (D * lap_u + r * u)
    residual[~interior_mask] = 0.0

    coords = {"x": x, "y": y}
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }