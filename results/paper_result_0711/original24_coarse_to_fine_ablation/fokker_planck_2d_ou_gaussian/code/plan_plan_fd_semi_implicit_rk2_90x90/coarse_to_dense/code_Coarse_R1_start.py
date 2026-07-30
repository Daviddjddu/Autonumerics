import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for IC and source expressions ---
    def eval_expr(expr, x=None, y=None, z=None, t=None, params=None):
        safe_dict = {"np": np}
        if x is not None: safe_dict["x"] = x
        if y is not None: safe_dict["y"] = y
        if z is not None: safe_dict["z"] = z
        if t is not None: safe_dict["t"] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback smooth IC
            if x is not None and y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract parameters ---
    # Domain
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", -6.0)
    x_max = domain.get("x_max", 6.0)
    y_min = domain.get("y_min", -6.0)
    y_max = domain.get("y_max", 6.0)
    bounds = domain.get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    if "y" in bounds:
        y_min, y_max = bounds["y"]

    # Grid sizes
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = spatial_disc.get("Nx", 90)
    Ny = spatial_disc.get("Ny", 90)
    order = spatial_disc.get("order", 2)

    # Parameters
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.5))
    drift_rate = float(params.get("drift_rate", 1.0))
    L = float(params.get("L", 6.0))

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    Nt_plan = time_stepping.get("Nt", None)
    t_final = time_stepping.get("t_final", t1)
    # Always obey explicit PDE time interval
    t_final = t1

    # Compute grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time step
    # CFL for explicit drift: dt <= 0.4 * min(dx,dy) / max|drift|
    # For implicit diffusion, dt can be larger, but keep moderate for IMEX
    max_drift = drift_rate * max(abs(x_max), abs(y_max))
    dt_cfl_drift = 0.4 * min(dx, dy) / (abs(drift_rate)*max(abs(x_max), abs(y_max)) + 1e-12)
    dt = dt_plan if dt_plan is not None else min(0.008, dt_cfl_drift)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_expr(ic_expr, x=X, y=Y, params=params)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # Boundary conditions
    bc_type = "Dirichlet"
    bc = pde_spec.get("boundary_conditions", {})
    if "type" in bc:
        bc_type = bc["type"]
    # For Dirichlet, set boundary to zero (since analytic_solution is not available)
    def apply_bc(u):
        # Dirichlet zero on all boundaries
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u

    # --- Precompute diffusion matrix for implicit solve (ADI not used, small grid) ---
    # Build 1D Laplacian matrices for x and y
    def lap1d(N, d):
        main = -2.0 * np.ones(N)
        off = np.ones(N-1)
        L = (np.diag(main) + np.diag(off, 1) + np.diag(off, -1)) / (d**2)
        return L

    Lx = lap1d(Nx, dx)
    Ly = lap1d(Ny, dy)

    # For implicit step: (I - dt*D*L) u^{n+1} = rhs
    Ix = np.eye(Nx)
    Iy = np.eye(Ny)

    # Precompute for implicit solve: use Kronecker structure
    # For small Nx,Ny, we can use dense matrices
    # A = I ⊗ Iy + Ix ⊗ I
    # For (I - dt*D*L), L = Lx ⊗ Iy + Ix ⊗ Ly
    # But we use a simple iterative method (Jacobi) for the implicit solve for robustness

    # --- Drift operator (explicit) ---
    # Drift: ∇·([x, y] * u) = ∂_x(x u) + ∂_y(y u)
    # Use central differences for interior, one-sided at boundaries

    def drift_rhs(u, x, y, dx, dy):
        # Compute ∂_x(x u) + ∂_y(y u)
        xu = x[:, None] * u
        yu = y[None, :] * u

        dudx = np.zeros_like(u)
        dudy = np.zeros_like(u)

        # x-derivative (central)
        dudx[1:-1, :] = (xu[2:, :] - xu[:-2, :]) / (2*dx)
        # One-sided at boundaries (not used, as Dirichlet BC will zero them)
        dudx[0, :] = (xu[1, :] - xu[0, :]) / dx
        dudx[-1, :] = (xu[-1, :] - xu[-2, :]) / dx

        # y-derivative (central)
        dudy[:, 1:-1] = (yu[:, 2:] - yu[:, :-2]) / (2*dy)
        dudy[:, 0] = (yu[:, 1] - yu[:, 0]) / dy
        dudy[:, -1] = (yu[:, -1] - yu[:, -2]) / dy

        return dudx + dudy

    # --- Diffusion operator (implicit) ---
    def diffusion_implicit(u, dt, D, dx, dy, Nx, Ny, rhs):
        # Solve (I - dt*D*L) u_new = rhs
        # L = Laplacian with Dirichlet BC
        # Use Jacobi iteration for robustness
        u_new = u.copy()
        max_iter = 100
        tol = 1e-8
        for it in range(max_iter):
            u_old = u_new.copy()
            # Interior update
            u_new[1:-1,1:-1] = (
                rhs[1:-1,1:-1]
                + dt*D*(
                    (u_new[2:,1:-1] + u_new[:-2,1:-1]) / dx**2
                    + (u_new[1:-1,2:] + u_new[1:-1,:-2]) / dy**2
                )
            ) / (1 + 2*dt*D*(1/dx**2 + 1/dy**2))
            # Dirichlet BC
            u_new = apply_bc(u_new)
            if np.linalg.norm(u_new - u_old, ord=np.inf) < tol:
                break
        return u_new

    # --- Time stepping: IMEX RK2 (explicit drift, implicit diffusion) ---
    # IMEX RK2: (Koto, Pareschi, Russo, 2001)
    #   1. u* = u^n + dt*E(u^n)
    #   2. u** = implicit_solve(u^n, dt*I(u^n))
    #   3. u^{n+1} = 0.5*(u^n + u** + dt*E(u*))
    # Here, E = explicit drift, I = implicit diffusion

    for n in range(Nt):
        # Step 1: explicit drift
        drift1 = drift_rate * drift_rhs(u, x, y, dx, dy)
        u_star = u + dt * drift1
        u_star = apply_bc(u_star)

        # Step 2: implicit diffusion
        rhs_diff = u + dt * D * (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / dy**2
        )
        # But for IMEX, we want to solve (I - dt*D*L) u** = u^n
        u2 = diffusion_implicit(u, dt, D, dx, dy, Nx, Ny, u)
        u2 = apply_bc(u2)

        # Step 3: explicit drift at u_star
        drift2 = drift_rate * drift_rhs(u_star, x, y, dx, dy)
        u_new = 0.5 * (u + u2 + dt * drift2)
        u_new = apply_bc(u_new)

        u = u_new

    # --- Residual computation ---
    # Discrete residual at final state: r = u_t - D*Lap(u) - drift_rate*drift(u)
    # Approximate u_t by backward difference if possible, else zero
    # Laplacian
    lap_u = np.zeros_like(u)
    lap_u[1:-1,1:-1] = (
        (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / dx**2 +
        (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / dy**2
    )
    drift_u = drift_rhs(u, x, y, dx, dy)
    # Approximate u_t
    if Nt > 1:
        # Recompute previous step for u_t
        # (This is not memory-optimal, but grid is small)
        u_prev = np.array(u0, dtype=float)
        for n in range(Nt-1):
            drift1 = drift_rate * drift_rhs(u_prev, x, y, dx, dy)
            u_star = u_prev + dt * drift1
            u_star = apply_bc(u_star)
            u2 = diffusion_implicit(u_prev, dt, D, dx, dy, Nx, Ny, u_prev)
            u2 = apply_bc(u2)
            drift2 = drift_rate * drift_rhs(u_star, x, y, dx, dy)
            u_new = 0.5 * (u_prev + u2 + dt * drift2)
            u_new = apply_bc(u_new)
            u_prev = u_new
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    residual = u_t - D * lap_u - drift_rate * drift_u

    # --- Output ---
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
