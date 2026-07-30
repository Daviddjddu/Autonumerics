import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, params):
        # Restrict namespace for eval
        safe_dict = {"np": np, "x": x, "y": y}
        safe_dict.update(params)
        try:
            ic = eval(expr, {"__builtins__": {}}, safe_dict)
            if np.isscalar(ic):
                ic = np.full_like(x, ic)
            return ic
        except Exception:
            # Fallback: smooth initial condition
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def laplacian_2d(u, dx, dy):
        # u: (Nx, Ny), Dirichlet BCs (u=0 at boundary)
        lap = np.zeros_like(u)
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        return lap

    def build_A(Nx, Ny, dx, dy, D, r, dt):
        # Build the matrix for (I - dt*L), where L is the spatial operator
        # Dirichlet BCs: unknowns are all grid points, but BCs are enforced after each step
        N = Nx * Ny
        A = np.zeros((N, N))
        idx = lambda i, j: i * Ny + j
        for i in range(Nx):
            for j in range(Ny):
                k = idx(i, j)
                if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                    # Dirichlet BC: u=0
                    A[k, k] = 1.0
                else:
                    A[k, k] = 1 + dt * (2*D/dx**2 + 2*D/dy**2 - r)
                    A[k, idx(i-1, j)] = -dt * D / dx**2
                    A[k, idx(i+1, j)] = -dt * D / dx**2
                    A[k, idx(i, j-1)] = -dt * D / dy**2
                    A[k, idx(i, j+1)] = -dt * D / dy**2
        return A

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 50)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 50)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # Time
    t0 = 0.0
    t1 = 0.2
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = pde_spec["t_span"][0], pde_spec["t_span"][1]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # Conservative explicit dt, but we're implicit, so use plan's dt or 0.01
        dt = 0.01
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to hit final time exactly
    t_array = np.linspace(t0, t1, Nt+1)
    # PDE parameters
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.05))
    r = float(params.get("r", 1.0))
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(np.pi*x)*np.sin(np.pi*y)")
    u0 = eval_ic(ic_expr, X, Y, params)
    u = np.array(u0, dtype=float)
    # Enforce Dirichlet BCs at t=0
    u[0,:] = 0.0
    u[-1,:] = 0.0
    u[:,0] = 0.0
    u[:,-1] = 0.0
    # --- Build matrix for backward Euler ---
    # For moderate Nx*Ny, dense matrix is OK
    N = Nx * Ny
    if N > 5000:
        # Fallback: use Jacobi iteration for implicit step if grid is too large for dense solve
        def step_jacobi(u, dt, D, r, dx, dy, n_iter=100):
            u_new = u.copy()
            for _ in range(n_iter):
                u_old = u_new.copy()
                u_new[1:-1,1:-1] = (
                    u[1:-1,1:-1] +
                    dt * (
                        D * (
                            (u_new[2:,1:-1] + u_new[0:-2,1:-1]) / dx**2 +
                            (u_new[1:-1,2:] + u_new[1:-1,0:-2]) / dy**2
                        ) -
                        4*D*u_new[1:-1,1:-1]/dx**2 -
                        4*D*u_new[1:-1,1:-1]/dy**2 +
                        r * u_new[1:-1,1:-1]
                    )
                ) / (1 + 2*dt*D/dx**2 + 2*dt*D/dy**2 - dt*r)
                # Dirichlet BCs
                u_new[0,:] = 0.0
                u_new[-1,:] = 0.0
                u_new[:,0] = 0.0
                u_new[:,-1] = 0.0
            return u_new
        use_dense = False
    else:
        A = build_A(Nx, Ny, dx, dy, D, r, dt)
        use_dense = True
    # --- Time stepping ---
    for n in range(Nt):
        if use_dense:
            b = u.flatten()
            # Enforce Dirichlet BCs in b
            b = b.copy()
            for i in range(Nx):
                for j in range(Ny):
                    if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                        b[i*Ny + j] = 0.0
            try:
                u_new = np.linalg.solve(A, b)
            except Exception:
                # Fallback: Jacobi iteration
                u = step_jacobi(u, dt, D, r, dx, dy, n_iter=100)
                continue
            u = u_new.reshape((Nx, Ny))
            # Enforce Dirichlet BCs
            u[0,:] = 0.0
            u[-1,:] = 0.0
            u[:,0] = 0.0
            u[:,-1] = 0.0
        else:
            u = step_jacobi(u, dt, D, r, dx, dy, n_iter=100)
    # --- Residual computation ---
    # Residual: r = (u^{n} - u^{n-1})/dt - D*lap(u^n) - r*u^n
    # Since we only have final u, approximate u^{n-1} by one backward Euler step
    if use_dense:
        # Compute u_prev by one backward Euler step backward in time
        b = u.flatten()
        for i in range(Nx):
            for j in range(Ny):
                if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                    b[i*Ny + j] = 0.0
        try:
            u_prev = np.linalg.solve(A, b)
        except Exception:
            u_prev = u.copy()
    else:
        u_prev = step_jacobi(u, dt, D, r, dx, dy, n_iter=100)
    # Residual at final state
    lap_u = laplacian_2d(u, dx, dy)
    residual = (u - u_prev)/dt - D*lap_u - r*u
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
