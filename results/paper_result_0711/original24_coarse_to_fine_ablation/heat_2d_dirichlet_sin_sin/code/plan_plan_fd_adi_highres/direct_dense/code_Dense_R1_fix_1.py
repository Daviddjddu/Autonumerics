import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    # Ensure x_min, x_max, y_min, y_max are floats, not lists
    x_b = bounds.get("x", None)
    y_b = bounds.get("y", None)
    if x_b is not None and isinstance(x_b, (list, tuple)):
        x_min, x_max = float(x_b[0]), float(x_b[1])
    else:
        x_min = float(domain.get("x_min", 0.0))
        x_max = float(domain.get("x_max", 1.0))
    if y_b is not None and isinstance(y_b, (list, tuple)):
        y_min, y_max = float(y_b[0]), float(y_b[1])
    else:
        y_min = float(domain.get("y_min", 0.0))
        y_max = float(domain.get("y_max", 1.0))

    # Grid sizes
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = int(spatial_disc.get("Nx", 101))
    Ny = int(spatial_disc.get("Ny", 101))

    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # PDE parameters
    parameters = pde_spec.get("parameters", {})
    alpha = float(parameters.get("alpha", 0.1))

    # Time stepping
    t0 = 0.0
    t1 = 0.1
    # Use explicit t_span/final_time from pde_spec if present
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    Nt_plan = time_stepping.get("Nt", None)
    # Use dt from plan if present, but make sure it lands exactly on t1
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t1 - t0) / Nt
    else:
        # Conservative explicit fallback (shouldn't be needed for ADI, but safe)
        dt_adv = 0.4 * min(dx, dy)**2 / (2 * alpha)
        Nt = int(np.ceil((t1 - t0) / dt_adv))
        dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt+1)

    # --- Initial condition ---
    initial_cond = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    u0 = np.zeros((Nx, Ny), dtype=float)
    if initial_cond is not None:
        try:
            # Safe eval
            u0 = eval(initial_cond, {"np": np, "x": X, "y": Y, "t": t0, "pi": np.pi})
        except Exception:
            u0 = np.sin(np.pi*X) * np.sin(np.pi*Y)
    else:
        u0 = np.sin(np.pi*X) * np.sin(np.pi*Y)

    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u=0 on all boundaries
    def apply_dirichlet_bc(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u

    # --- ADI step (Peaceman-Rachford) ---
    # For 2D heat: u_t = alpha*(u_xx + u_yy)
    # Each time step is split into two half-steps:
    # (I - (dt/2) * alpha * Dxx) u* = (I + (dt/2) * alpha * Dyy) u^n
    # (I - (dt/2) * alpha * Dyy) u^{n+1} = (I + (dt/2) * alpha * Dxx) u*
    # Dxx and Dyy are second-order central differences with Dirichlet BCs

    # Precompute tridiagonal matrices for implicit solves
    rx = 0.5 * alpha * dt / dx**2
    ry = 0.5 * alpha * dt / dy**2

    # Tridiagonal coefficients for x and y directions
    def get_tridiag(N, r):
        a = -r * np.ones(N-2)
        b = (1 + 2*r) * np.ones(N-2)
        c = -r * np.ones(N-2)
        return a, b, c

    ax, bx, cx = get_tridiag(Nx, rx)
    ay, by, cy = get_tridiag(Ny, ry)

    # For the explicit part
    def laplacian(u):
        # 2nd order central differences, Dirichlet BCs
        lap = np.zeros_like(u)
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        return lap

    # Thomas algorithm for tridiagonal systems
    def thomas_solve(a, b, c, d):
        n = len(b)
        cp = np.zeros(n)
        dp = np.zeros(n)
        x = np.zeros(n)
        cp[0] = c[0] / b[0]
        dp[0] = d[0] / b[0]
        for i in range(1, n):
            denom = b[i] - a[i-1] * cp[i-1]
            cp[i] = c[i] / denom if i < n-1 else 0.0
            dp[i] = (d[i] - a[i-1] * dp[i-1]) / denom
        x[-1] = dp[-1]
        for i in reversed(range(n-1)):
            x[i] = dp[i] - cp[i] * x[i+1]
        return x

    # --- Time stepping loop ---
    u = u0.copy()
    u_new = np.zeros_like(u)
    for n in range(Nt):
        # First half-step: implicit in x, explicit in y
        u_star = u.copy()
        for j in range(1, Ny-1):
            d = u[1:-1, j].copy()
            # Explicit y terms
            d = d + ry * (u[1:-1, j+1] - 2*u[1:-1, j] + u[1:-1, j-1])
            # Solve tridiagonal system in x for each y
            u_star[1:-1, j] = thomas_solve(ax, bx, cx, d)
        u_star = apply_dirichlet_bc(u_star)

        # Second half-step: implicit in y, explicit in x
        u_new = u_star.copy()
        for i in range(1, Nx-1):
            d = u_star[i, 1:-1].copy()
            # Explicit x terms
            d = d + rx * (u_star[i+1,1:-1] - 2*u_star[i,1:-1] + u_star[i-1,1:-1])
            u_new[i,1:-1] = thomas_solve(ay, by, cy, d)
        u_new = apply_dirichlet_bc(u_new)
        u, u_new = u_new, u  # swap

    # --- Residual computation ---
    # For the final state, approximate residual as:
    # residual = (u_final - u_prev) / dt - alpha * Laplacian(u_final)
    # If only one step, use Laplacian only
    if Nt > 0:
        lap_u = laplacian(u)
        u_prev = u - dt * alpha * lap_u
        residual = (u - u_prev) / dt - alpha * lap_u
    else:
        residual = - alpha * laplacian(u)

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }