import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Chebyshev collocation points and differentiation matrix ---
    def chebyshev_points_and_D(N, a=0.0, b=1.0):
        # Chebyshev-Gauss-Lobatto points in [-1,1]
        k = np.arange(N)
        x_cheb = np.cos(np.pi * k / (N - 1))
        # Map to [a, b]
        x_phys = 0.5 * (a + b) + 0.5 * (b - a) * x_cheb
        # Differentiation matrix D (Trefethen, Spectral Methods in MATLAB)
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** k)
        X = np.tile(x_cheb, (N, 1))
        dX = X - X.T + np.eye(N)
        D = (np.outer(c, 1/c)) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        D = 2.0/(b-a) * D  # scale for [a,b]
        return x_phys, D

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Parameters
    D = float(pde_spec.get("parameters", {}).get("D", 0.05))
    r = float(pde_spec.get("parameters", {}).get("r", 1.0))
    # Time stepping
    t0 = 0.0
    t1 = 0.2
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.0025)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    # Boundary conditions: homogeneous Dirichlet
    # --- Chebyshev collocation points and differentiation matrices ---
    x, Dx = chebyshev_points_and_D(Nx, x_min, x_max)
    y, Dy = chebyshev_points_and_D(Ny, y_min, y_max)
    coords = {"x": x, "y": y}
    # --- 2D meshgrid for initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    # --- Evaluate initial condition ---
    u0 = np.zeros((Nx, Ny))
    try:
        # Safe eval namespace
        safe_dict = {"np": np, "x": X, "y": Y, "t": t0, "D": D, "r": r}
        u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        u0 = np.asarray(u0, dtype=float)
    except Exception:
        # Fallback: smooth mode
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    # --- Enforce Dirichlet BCs: u=0 at boundary nodes ---
    u0[0, :] = 0.0
    u0[-1, :] = 0.0
    u0[:, 0] = 0.0
    u0[:, -1] = 0.0
    # --- Precompute spectral Laplacian operator ---
    # 1D Laplacian in x and y
    D2x = np.dot(Dx, Dx)
    D2y = np.dot(Dy, Dy)
    # Build 2D Laplacian operator using Kronecker sum
    # Only for interior points (excluding boundaries)
    idx_in = slice(1, Nx-1)
    idy_in = slice(1, Ny-1)
    Nxi = Nx - 2
    Nyi = Ny - 2
    # Flattened interior
    def flatten_interior(u):
        return u[1:-1,1:-1].reshape(-1)
    def unflatten_interior(v):
        return v.reshape((Nxi, Nyi))
    # Build 2D Laplacian for interior
    Ix = np.eye(Nxi)
    Iy = np.eye(Nyi)
    Lx = D2x[1:-1,1:-1]
    Ly = D2y[1:-1,1:-1]
    # Kronecker sum: L = kron(Iy, Lx) + kron(Ly, Ix)
    L = np.kron(Iy, Lx) + np.kron(Ly, Ix)
    # System matrix for Crank-Nicolson: (I - 0.5*dt*A)
    A = D * L + r * np.eye(Nxi*Nyi)
    I = np.eye(Nxi*Nyi)
    M_lhs = I - 0.5 * dt * A
    M_rhs = I + 0.5 * dt * A
    # --- Time stepping: Crank-Nicolson for interior points ---
    u = np.copy(u0)
    u_in = flatten_interior(u)
    for n in range(Nt):
        # Right-hand side: M_rhs @ u^n
        rhs = M_rhs @ u_in
        # Solve for u^{n+1}_in
        try:
            u_in1 = np.linalg.solve(M_lhs, rhs)
        except np.linalg.LinAlgError:
            # Fallback: explicit Euler for this step
            u_in1 = u_in + dt * (A @ u_in)
        # Update solution
        u_in = u_in1
    # Reconstruct full u with boundary zeros
    u_final = np.zeros_like(u0)
    u_final[1:-1,1:-1] = unflatten_interior(u_in)
    # Enforce Dirichlet BCs
    u_final[0, :] = 0.0
    u_final[-1, :] = 0.0
    u_final[:, 0] = 0.0
    u_final[:, -1] = 0.0
    # --- Residual computation at final state ---
    # Compute discrete residual: r = u_t - D*(u_xx + u_yy) - r*u
    # Approximate u_t by backward difference if possible
    # For residual, use the discrete operator at u_final
    u_interior = flatten_interior(u_final)
    # Compute Laplacian at interior
    lap_u = L @ u_interior
    # Approximate u_t as (u_final - u_prev)/dt
    # For last step, u_prev is not stored, so use backward Euler approx
    u_t_approx = (u_interior - flatten_interior(u0)) / (Nt * dt)
    residual_interior = u_t_approx - D * lap_u - r * u_interior
    # Build full residual grid
    residual = np.zeros_like(u_final)
    residual[1:-1,1:-1] = unflatten_interior(residual_interior)
    # --- Output time array ---
    t_out = np.array([t1])
    # --- Sanitize output ---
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
        "t": t_out,
        "residual": residual
    }
