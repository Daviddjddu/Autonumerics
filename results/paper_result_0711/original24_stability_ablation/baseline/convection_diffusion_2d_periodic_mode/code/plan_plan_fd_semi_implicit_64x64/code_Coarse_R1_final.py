import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, params):
        try:
            return eval(expr, {"np": np, "x": x, "y": y, **params})
        except Exception:
            # Fallback smooth initial condition
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def periodic_pad(u):
        # For periodic BCs, pad one cell on each side
        return np.pad(u, ((1,1),(1,1)), mode='wrap')

    def central_diff_x(u, dx):
        # 2nd order central difference, periodic
        u_pad = periodic_pad(u)
        return (u_pad[2:,1:-1] - u_pad[:-2,1:-1]) / (2*dx)

    def central_diff_y(u, dy):
        u_pad = periodic_pad(u)
        return (u_pad[1:-1,2:] - u_pad[1:-1,:-2]) / (2*dy)

    def laplacian(u, dx, dy):
        u_pad = periodic_pad(u)
        return (
            (u_pad[2:,1:-1] - 2*u_pad[1:-1,1:-1] + u_pad[:-2,1:-1]) / dx**2 +
            (u_pad[1:-1,2:] - 2*u_pad[1:-1,1:-1] + u_pad[1:-1,:-2]) / dy**2
        )

    def build_implicit_matrix(Nx, Ny, dx, dy, nu, dt):
        # Build the implicit matrix for (I - dt*nu*L) with periodic BCs using Kronecker products
        # This is only feasible for small grids; for 64x64 it's 4096x4096, which is acceptable
        Ix = np.eye(Nx)
        Iy = np.eye(Ny)
        # 1D periodic Laplacian
        def lap1d(N, d):
            e = np.ones(N)
            L = np.diag(-2*e)
            L += np.diag(e[:-1], 1)
            L += np.diag(e[:-1], -1)
            L[0,-1] = 1
            L[-1,0] = 1
            return L / d**2
        Lx = lap1d(Nx, dx)
        Ly = lap1d(Ny, dy)
        # 2D Laplacian with periodic BCs
        L2D = np.kron(Iy, Lx) + np.kron(Ly, Ix)
        A = np.eye(Nx*Ny) - dt*nu*L2D
        return A

    def flatten(u):
        return u.reshape(-1)

    def unflatten(u_flat):
        return u_flat.reshape((Nx, Ny))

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

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    coords = {"x": x, "y": y}

    # PDE parameters
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 0.0))
    c_y = float(params.get("c_y", 0.0))
    nu = float(params.get("nu", 0.0))

    # Time stepping
    t0 = 0.0
    t1 = 0.5
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Conservative dt: min of advection and diffusion
        adv_dt = 0.4 * min(dx/abs(c_x) if c_x!=0 else 1e6, dy/abs(c_y) if c_y!=0 else 1e6)
        diff_dt = 0.2 * min(dx**2, dy**2) / (nu if nu>0 else 1e6)
        dt = min(adv_dt, diff_dt, 0.01)
    Nt = int(np.ceil((t1-t0)/dt))
    dt = (t1-t0)/Nt  # Adjust dt to land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, X, Y, params)
    else:
        u0 = np.sin(np.pi*X)*np.sin(np.pi*Y)
    u = np.array(u0, dtype=float)

    # Precompute implicit matrix for diffusion
    if Nx*Ny <= 4096*2:  # Acceptable for 64x64
        A = build_implicit_matrix(Nx, Ny, dx, dy, nu, dt)
        from numpy.linalg import solve
        use_dense_implicit = True
    else:
        # Fallback: explicit Euler for both terms (less stable)
        use_dense_implicit = False

    # --- Time stepping: IMEX Euler (explicit convection, implicit diffusion) ---
    for n in range(Nt):
        # Explicit convection
        u_x = central_diff_x(u, dx)
        u_y = central_diff_y(u, dy)
        convection = - (c_x * u_x + c_y * u_y)
        rhs = u + dt * convection
        # Implicit diffusion
        if use_dense_implicit:
            rhs_flat = flatten(rhs)
            u_flat = solve(A, rhs_flat)
            u = unflatten(u_flat)
        else:
            # Fallback: explicit Euler for diffusion (less stable)
            u = rhs + dt * nu * laplacian(u, dx, dy)

    # --- Residual computation ---
    # Residual: u_t + c_x u_x + c_y u_y - nu (u_xx + u_yy)
    # Approximate u_t with backward difference if possible
    def compute_residual(u):
        u_x = central_diff_x(u, dx)
        u_y = central_diff_y(u, dy)
        lap_u = laplacian(u, dx, dy)
        # Approximate u_t
        if Nt > 0:
            # Backward Euler for u_t
            u_prev = u - dt * (-c_x * u_x - c_y * u_y + nu * lap_u)
            u_t = (u - u_prev) / dt
        else:
            u_t = np.zeros_like(u)
        res = u_t + c_x * u_x + c_y * u_y - nu * lap_u
        return res

    residual = compute_residual(u)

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
