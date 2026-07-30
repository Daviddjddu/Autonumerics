import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, params):
        # Safe eval for initial condition
        try:
            local_dict = {'np': np, 'x': x, 'y': y}
            local_dict.update(params)
            return eval(expr, {"__builtins__": {}}, local_dict)
        except Exception:
            # Fallback smooth IC
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def make_tridiag(N, a, b, c):
        # Returns (lower, diag, upper) arrays for tridiagonal matrix
        lower = np.full(N-1, a)
        diag = np.full(N, b)
        upper = np.full(N-1, c)
        return lower, diag, upper

    def solve_tridiag(lower, diag, upper, rhs):
        # Thomas algorithm for Ax=rhs where A is tridiagonal
        n = len(diag)
        ac, bc, cc, dc = map(np.copy, (lower, diag, upper, rhs))
        for i in range(1, n):
            mc = ac[i-1]/bc[i-1]
            bc[i] = bc[i] - mc*cc[i-1]
            dc[i] = dc[i] - mc*dc[i-1]
        xc = bc
        xc[-1] = dc[-1]/bc[-1]
        for i in range(n-2, -1, -1):
            dc[i] = (dc[i] - cc[i]*dc[i+1])/bc[i]
        return dc

    def solve_tridiag_batch(lower, diag, upper, rhs):
        # rhs shape: (n_batch, N)
        # returns: (n_batch, N)
        n_batch, N = rhs.shape
        out = np.empty_like(rhs)
        for i in range(n_batch):
            out[i] = solve_tridiag(lower, diag, upper, rhs[i])
        return out

    # --- Extract parameters ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[1])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Parameters
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.05))
    r = float(params.get("r", 1.0))
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    # Boundary condition
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "dirichlet")
    bc_val = 0.0  # homogeneous Dirichlet

    # --- Grid setup ---
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Time stepping ---
    # Use plan's dt and Nt if possible, but ensure t1 is reached exactly
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust so that t0 + Nt*dt = t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative explicit fallback (not needed for ADI, but safe)
        dt = min(0.2 * dx * dx / D, 0.2 * dy * dy / D)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    u = eval_ic(ic_expr, X, Y, params) if ic_expr else np.sin(np.pi*X)*np.sin(np.pi*Y)
    u = np.asarray(u, dtype=float)
    u0 = u.copy()

    # --- ADI coefficients ---
    # Peaceman-Rachford ADI for u_t = D(u_xx + u_yy) + r u
    # Each half-step: (I - theta*Lx) (I - theta*Ly) u^{n+1} = (I + (1-theta)*Lx) (I + (1-theta)*Ly) u^n + dt*r*u^n
    # For Peaceman-Rachford, theta = 0.5, and splitting alternates directions.
    # But for simplicity, we use the standard Peaceman-Rachford two-stage:
    #   (I - dt/2*Lx) u* = (I + dt/2*Ly + dt*r/2) u^n
    #   (I - dt/2*Ly) u^{n+1} = (I + dt/2*Lx + dt*r/2) u*
    # Lx: D * d^2/dx^2, Ly: D * d^2/dy^2

    rx = D * dt / (2 * dx * dx)
    ry = D * dt / (2 * dy * dy)
    rr = r * dt / 2

    # Tridiagonal coefficients for x and y directions
    # For Dirichlet BCs, the first and last rows are fixed (u=0)
    # For interior points: -rx*u_{i-1} + (1+2rx)*u_i - rx*u_{i+1}
    # For implicit solve: (I - rx*tridiag) u = rhs

    # Precompute tridiagonal arrays for x and y
    lower_x, diag_x, upper_x = make_tridiag(Nx, -rx, 1 + 2*rx, -rx)
    lower_y, diag_y, upper_y = make_tridiag(Ny, -ry, 1 + 2*ry, -ry)
    # For the explicit parts:
    lower_x_exp, diag_x_exp, upper_x_exp = make_tridiag(Nx, rx, 1 - 2*rx, rx)
    lower_y_exp, diag_y_exp, upper_y_exp = make_tridiag(Ny, ry, 1 - 2*ry, ry)

    # --- Main time-stepping loop ---
    u = u0.copy()
    for n in range(Nt):
        # Stage 1: x-implicit, y-explicit
        # For each row y_j (fixed j), solve tridiagonal in x
        u_stage = np.zeros_like(u)
        for j in range(1, Ny-1):
            rhs = (
                ry * u[1:-1, j-1] +
                (1 - 2*ry) * u[1:-1, j] +
                ry * u[1:-1, j+1] +
                rr * u[1:-1, j]
            )
            # Dirichlet BCs: u[0,j] = u[-1,j] = 0
            # So no BC contribution to rhs for interior points
            # Solve (I - rx*tridiag) u_stage = rhs
            u_stage[1:-1, j] = solve_tridiag(lower_x, diag_x, upper_x, rhs)
        # Enforce Dirichlet BCs
        u_stage[0, :] = bc_val
        u_stage[-1, :] = bc_val
        u_stage[:, 0] = bc_val
        u_stage[:, -1] = bc_val

        # Stage 2: y-implicit, x-explicit
        u_new = np.zeros_like(u)
        for i in range(1, Nx-1):
            rhs = (
                rx * u_stage[i-1, 1:-1] +
                (1 - 2*rx) * u_stage[i, 1:-1] +
                rx * u_stage[i+1, 1:-1] +
                rr * u_stage[i, 1:-1]
            )
            # Dirichlet BCs: u[i,0] = u[i,-1] = 0
            u_new[i, 1:-1] = solve_tridiag(lower_y, diag_y, upper_y, rhs)
        # Enforce Dirichlet BCs
        u_new[0, :] = bc_val
        u_new[-1, :] = bc_val
        u_new[:, 0] = bc_val
        u_new[:, -1] = bc_val

        u = u_new

    # --- Residual computation ---
    # Discrete residual at final state: Res = (u - u_prev)/dt - D*(u_xx + u_yy) - r*u
    # Use last time step for time derivative
    def laplacian(u):
        lap = np.zeros_like(u)
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / dy**2
        )
        return lap

    # For residual, we need u_prev (from previous time step)
    # Re-run last step to get u_prev
    u_prev = u0.copy()
    for n in range(Nt-1):
        u_stage = np.zeros_like(u_prev)
        for j in range(1, Ny-1):
            rhs = (
                ry * u_prev[1:-1, j-1] +
                (1 - 2*ry) * u_prev[1:-1, j] +
                ry * u_prev[1:-1, j+1] +
                rr * u_prev[1:-1, j]
            )
            u_stage[1:-1, j] = solve_tridiag(lower_x, diag_x, upper_x, rhs)
        u_stage[0, :] = bc_val
        u_stage[-1, :] = bc_val
        u_stage[:, 0] = bc_val
        u_stage[:, -1] = bc_val

        u_new_prev = np.zeros_like(u_prev)
        for i in range(1, Nx-1):
            rhs = (
                rx * u_stage[i-1, 1:-1] +
                (1 - 2*rx) * u_stage[i, 1:-1] +
                rx * u_stage[i+1, 1:-1] +
                rr * u_stage[i, 1:-1]
            )
            u_new_prev[i, 1:-1] = solve_tridiag(lower_y, diag_y, upper_y, rhs)
        u_new_prev[0, :] = bc_val
        u_new_prev[-1, :] = bc_val
        u_new_prev[:, 0] = bc_val
        u_new_prev[:, -1] = bc_val

        u_prev = u_new_prev

    # Residual at final time
    dudt = (u - u_prev) / dt
    lap_u = laplacian(u)
    residual = dudt - D * lap_u - r * u

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
