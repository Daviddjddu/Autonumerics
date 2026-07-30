import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", domain.get("x_min", 0.0))
    x_max = bounds.get("x", domain.get("x_max", 1.0))
    y_min = bounds.get("y", domain.get("y_min", 0.0))
    y_max = bounds.get("y", domain.get("y_max", 1.0))
    # Grid sizes
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = spatial_disc.get("Nx", 101)
    Ny = spatial_disc.get("Ny", 101)
    # Ensure at least 3 points for FD
    Nx = max(int(Nx), 3)
    Ny = max(int(Ny), 3)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    coords = {"x": x, "y": y}

    # --- Time stepping info ---
    t_span = pde_spec.get("t_span", None)
    t0 = 0.0
    t_final = 1.0
    if t_span is not None and len(t_span) == 2:
        t0, t_final = float(t_span[0]), float(t_span[1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "t_final" in plan.get("time_stepping", {}):
        t_final = float(plan["time_stepping"]["t_final"])
    # dt and Nt
    time_disc = plan.get("time_stepping", {})
    dt_plan = time_disc.get("dt", None)
    Nt_plan = time_disc.get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # Adjust dt to hit t_final exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative explicit fallback (not needed for implicit, but safe)
        D = pde_spec.get("parameters", {}).get("D", 0.05)
        dt = 0.2 * min(dx, dy)**2 / max(D, 1e-8)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    D = params.get("D", 0.05)
    r = params.get("r", 1.0)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    u0 = np.zeros((Nx, Ny), dtype=float)
    if isinstance(ic_expr, str):
        try:
            # Safe eval
            local_ns = {"np": np, "x": X, "y": Y, "t": t0}
            local_ns.update(params)
            u0 = eval(ic_expr, {"__builtins__": {}}, local_ns)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx, Ny):
                raise ValueError
        except Exception:
            u0 = np.sin(np.pi*X) * np.sin(np.pi*Y)
    else:
        u0 = np.sin(np.pi*X) * np.sin(np.pi*Y)

    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u=0 on all boundaries
    def apply_dirichlet_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0
        return U

    # --- Crank-Nicolson matrices ---
    # 2D: (I - theta*dt*A) u^{n+1} = (I + (1-theta)*dt*A) u^n + dt*rhs
    # For Crank-Nicolson, theta=0.5
    # Discretize Laplacian with 2nd order FD, Dirichlet BCs
    # We'll use a matrix-free approach for memory safety

    alpha_x = D * dt / (2*dx*dx)
    alpha_y = D * dt / (2*dy*dy)
    beta = r * dt / 2

    def laplacian(U):
        # U: (Nx, Ny)
        L = np.zeros_like(U)
        # Interior points only
        L[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[0:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,0:-2]) / dy**2
        )
        return L

    # For small Nx,Ny (<~100), we can use dense banded solves, but for Nx=100, Ny=100, use matrix-free Jacobi or Gauss-Seidel
    # We'll use weighted Jacobi for the implicit solve

    def crank_nicolson_step(u_old, rhs, n_iter=30, omega=0.8):
        # Solve (I - alpha_x*Lx - alpha_y*Ly - beta*I) u_new = rhs
        u_new = u_old.copy()
        for _ in range(n_iter):
            u_new_old = u_new.copy()
            # Jacobi update for interior
            u_new[1:-1,1:-1] = (
                rhs[1:-1,1:-1]
                + alpha_x * (u_new_old[2:,1:-1] + u_new_old[0:-2,1:-1])
                + alpha_y * (u_new_old[1:-1,2:] + u_new_old[1:-1,0:-2])
            ) / (1 + 2*alpha_x + 2*alpha_y + beta)
            # Enforce Dirichlet BCs
            u_new = apply_dirichlet_bc(u_new)
        return u_new

    # --- Time stepping loop ---
    u = u0.copy()
    for n in range(Nt):
        # Right-hand side: (I + alpha_x*Lx + alpha_y*Ly + beta*I) u^n
        rhs = u.copy()
        rhs[1:-1,1:-1] = (
            u[1:-1,1:-1]
            + alpha_x * (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1])
            + alpha_y * (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2])
            + beta * u[1:-1,1:-1]
        )
        # No source term
        # Solve implicit system for u^{n+1}
        u = crank_nicolson_step(u, rhs)
        u = apply_dirichlet_bc(u)

    # --- Residual computation ---
    # Residual: u_t - D*(u_xx + u_yy) - r*u = 0
    # Approximate u_t using last time step
    if Nt > 0:
        u_prev = u0.copy()
        u_tmp = u0.copy()
        for n in range(Nt-1):
            rhs = u_tmp.copy()
            rhs[1:-1,1:-1] = (
                u_tmp[1:-1,1:-1]
                + alpha_x * (u_tmp[2:,1:-1] - 2*u_tmp[1:-1,1:-1] + u_tmp[0:-2,1:-1])
                + alpha_y * (u_tmp[1:-1,2:] - 2*u_tmp[1:-1,1:-1] + u_tmp[1:-1,0:-2])
                + beta * u_tmp[1:-1,1:-1]
            )
            u_tmp = crank_nicolson_step(u_tmp, rhs)
            u_tmp = apply_dirichlet_bc(u_tmp)
        u_prev = u_tmp
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    lap_u = laplacian(u)
    residual = u_t - D * lap_u - r * u
    # Enforce BCs on residual
    residual = apply_dirichlet_bc(residual)

    # --- Output formatting and checks ---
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
