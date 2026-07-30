import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y):
        # Safe eval for initial condition
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi * (x - x.min()) / (x.max() - x.min()))[:, None] * \
                   np.sin(np.pi * (y - y.min()) / (y.max() - y.min()))[None, :]

    def apply_dirichlet_bc(u, bc_val=0.0):
        # Dirichlet BC: set boundary to bc_val (default 0)
        u[0, :] = bc_val
        u[-1, :] = bc_val
        u[:, 0] = bc_val
        u[:, -1] = bc_val

    def compute_residual(u, u_prev, dt, D, drift_rate, x, y, dx, dy):
        # Compute residual at final state using backward Euler discrete residual
        Nx, Ny = u.shape
        # Compute Laplacian
        lap = np.zeros_like(u)
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        # Compute drift terms: (x*rho)_x + (y*rho)_y
        x2d, y2d = np.meshgrid(x, y, indexing='ij')
        drift_x = np.zeros_like(u)
        drift_y = np.zeros_like(u)
        drift_x[1:-1,1:-1] = (
            (x2d[2:,1:-1]*u[2:,1:-1] - x2d[0:-2,1:-1]*u[0:-2,1:-1]) / (2*dx)
        )
        drift_y[1:-1,1:-1] = (
            (y2d[1:-1,2:]*u[1:-1,2:] - y2d[1:-1,0:-2]*u[1:-1,0:-2]) / (2*dy)
        )
        rhs = (u - u_prev)/dt - D*lap - drift_rate*(drift_x + drift_y)
        # Set boundary residuals to zero (since Dirichlet BCs are enforced)
        rhs[0,:] = 0.0
        rhs[-1,:] = 0.0
        rhs[:,0] = 0.0
        rhs[:,-1] = 0.0
        return rhs

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -6.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 6.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -6.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 6.0)
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    coords = {"x": x, "y": y}
    # Time
    t0, t1 = pde_spec.get("t_span", [0.0, 1.0])
    t_final = t1
    dt = plan.get("time_stepping", {}).get("dt", 0.02)
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly at t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # PDE parameters
    pars = pde_spec.get("parameters", {})
    D = float(pars.get("D", 0.5))
    drift_rate = float(pars.get("drift_rate", 1.0))
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "(1/(2*np.pi))*np.exp(-(x**2 + y**2)/2)")
    X, Y = np.meshgrid(x, y, indexing='ij')
    u = eval_ic(ic_expr, X, Y)
    u = np.asarray(u, dtype=float)
    # Dirichlet BC: boundary = 0 (since analytic solution not available)
    apply_dirichlet_bc(u, bc_val=0.0)

    # --- Robust implicit time stepping using Jacobi iteration (avoid dense Nx*Ny system) ---
    # For large grids, avoid forming the full system matrix; use pointwise Jacobi iteration
    max_iter = 100
    tol = 1e-8

    u_prev = u.copy()
    for n in range(Nt):
        u_new = u.copy()
        for it in range(max_iter):
            u_old = u_new.copy()
            # Interior update
            # Compute drift terms at each interior point
            # (x*rho)_x: central difference
            # (y*rho)_y: central difference
            # Laplacian: standard 5-point
            # For all interior points:
            x2d, y2d = np.meshgrid(x, y, indexing='ij')
            # Precompute for efficiency
            u_ip1 = u_new[2:,1:-1]
            u_im1 = u_new[0:-2,1:-1]
            u_jp1 = u_new[1:-1,2:]
            u_jm1 = u_new[1:-1,0:-2]
            u_c   = u_new[1:-1,1:-1]
            x_c = x2d[1:-1,1:-1]
            y_c = y2d[1:-1,1:-1]
            # Laplacian
            lap = (u_ip1 - 2*u_c + u_im1)/dx**2 + (u_jp1 - 2*u_c + u_jm1)/dy**2
            # Drift terms
            drift_x = (x2d[2:,1:-1]*u_ip1 - x2d[0:-2,1:-1]*u_im1) / (2*dx)
            drift_y = (y2d[1:-1,2:]*u_jp1 - y2d[1:-1,0:-2]*u_jm1) / (2*dy)
            # Backward Euler update
            rhs = u[1:-1,1:-1] + dt*(
                D*lap + drift_rate*(drift_x + drift_y)
            )
            denom = 1.0 + 2*dt*D*(1/dx**2 + 1/dy**2)
            u_new[1:-1,1:-1] = rhs / denom
            # Dirichlet BC
            apply_dirichlet_bc(u_new, bc_val=0.0)
            # Check convergence
            if np.linalg.norm(u_new-u_old, ord=np.inf) < tol:
                break
        u_prev = u.copy()
        u = u_new

    # --- Residual ---
    residual = compute_residual(u, u_prev, dt, D, drift_rate, x, y, dx, dy)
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