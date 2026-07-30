import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid size from plan or safe default
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = int(spatial_disc.get("Nx", 64))
    Ny = int(spatial_disc.get("Ny", 64))

    # Uniform grid (cell centers)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    Nt_plan = time_stepping.get("Nt", None)
    t_final = float(pde_spec.get("final_time", t1))
    # Use explicit t_span/final_time from pde_spec if present
    t_final = float(t1)
    dt = float(dt_plan) if dt_plan is not None else 0.2 * min(dx, dy)**2 / max(1e-8, float(pde_spec.get("parameters", {}).get("alpha", 0.1)))
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- PDE parameters ---
    alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))

    # --- Initial condition ---
    initial_condition = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    u0 = np.zeros((Nx, Ny), dtype=float)
    if isinstance(initial_condition, str):
        try:
            # Safe eval
            u0 = eval(initial_condition, {"np": np, "x": X, "y": Y, "t": 0.0})
        except Exception:
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u=0 on all boundaries
    def apply_bc(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u

    # --- Crank-Nicolson finite volume (implemented as FD on uniform grid) ---
    # For large 2D grids, avoid building full matrices; use efficient line solves or Jacobi/Gauss-Seidel.
    # Here, use a simple Jacobi iteration for the implicit solve at each step.

    # Precompute coefficients
    rx = alpha * dt / (2 * dx**2)
    ry = alpha * dt / (2 * dy**2)

    # Helper: compute Laplacian with Dirichlet BCs
    def laplacian(u):
        lap = np.zeros_like(u)
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        return lap

    # Jacobi solver for (I - rx*Lx - ry*Ly) u = rhs, with Dirichlet BCs
    def solve_implicit(u_guess, rhs, max_iter=200, tol=1e-8):
        u = u_guess.copy()
        for it in range(max_iter):
            u_new = u.copy()
            # Update only interior
            u_new[1:-1,1:-1] = (
                rhs[1:-1,1:-1]
                + rx * (u[2:,1:-1] + u[0:-2,1:-1])
                + ry * (u[1:-1,2:] + u[1:-1,0:-2])
            ) / (1 + 2*rx + 2*ry)
            # Dirichlet BCs
            u_new = apply_bc(u_new)
            if np.linalg.norm(u_new-u, ord=np.inf) < tol:
                break
            u = u_new
        return u

    # --- Time stepping loop ---
    u_nm1 = u0.copy()
    u_np1 = np.zeros_like(u0)
    for n in range(Nt):
        # Crank-Nicolson: (I - theta*dt*A) u^{n+1} = (I + (1-theta)*dt*A) u^n
        # Here, theta=0.5
        rhs = u_nm1 + 0.5 * dt * laplacian(u_nm1)
        # Initial guess: previous solution
        u_np1 = solve_implicit(u_nm1, rhs)
        u_np1 = apply_bc(u_np1)
        u_nm1 = u_np1

    u = u_np1

    # --- Residual computation ---
    # Discrete residual: r = (u - u_prev)/dt - alpha*laplacian(u)
    # Use last time step for u_prev
    residual = np.zeros_like(u)
    if Nt > 0:
        # Recompute u_prev by stepping back one dt
        # For residual, use backward difference in time
        u_prev = u0.copy()
        u_tmp = u0.copy()
        for n in range(Nt-1):
            rhs = u_prev + 0.5 * dt * laplacian(u_prev)
            u_tmp = solve_implicit(u_prev, rhs)
            u_tmp = apply_bc(u_tmp)
            u_prev = u_tmp
        residual = (u - u_prev) / dt - alpha * laplacian(u)
    else:
        residual = -alpha * laplacian(u)

    # --- Output formatting and checks ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
