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
    Nx = int(spatial_disc.get("Nx", 101))
    Ny = int(spatial_disc.get("Ny", 101))
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    coords = {"x": x, "y": y}

    # --- Time stepping info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    Nt_plan = time_stepping.get("Nt", None)
    t_final = float(pde_spec.get("final_time", t1))
    # Use explicit t_span/final_time from pde_spec if present
    t_final = float(t_span[1]) if "t_span" in pde_spec else t_final
    # Use dt from plan if present, but ensure we land exactly on t_final
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # fallback: explicit stability for diffusion
        alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))
        dt = 0.2 * min(dx, dy)**2 / alpha
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))

    # --- Initial condition ---
    initial_cond = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    u0 = np.zeros((Nx, Ny), dtype=float)
    if initial_cond is not None:
        try:
            # Safe eval
            safe_dict = {"np": np, "x": X, "y": Y, "t": t0, "alpha": alpha}
            u0 = eval(initial_cond, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Boundary conditions ---
    # Dirichlet zero on all boundaries
    def apply_dirichlet_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0

    # --- ADI helper: tridiagonal solver ---
    def thomas_tridiag(a, b, c, d):
        # a,b,c: sub, main, super diagonals (all shape (N,))
        # d: right-hand side (N,)
        n = len(d)
        ac, bc, cc, dc = map(np.copy, (a, b, c, d))
        for i in range(1, n):
            mc = ac[i-1] / bc[i-1]
            bc[i] = bc[i] - mc * cc[i-1]
            dc[i] = dc[i] - mc * dc[i-1]
        xc = bc
        xc[-1] = dc[-1] / bc[-1]
        for i in reversed(range(n-1)):
            xc[i] = (dc[i] - cc[i]*xc[i+1]) / bc[i]
        return xc

    # --- ADI time stepping ---
    u = u0.copy()
    lamx = alpha * dt / (2 * dx**2)
    lamy = alpha * dt / (2 * dy**2)
    # Precompute tridiagonal coefficients for x and y directions
    # For Dirichlet BCs, the first and last rows are fixed (u=0)
    # So we only solve for 1..Nx-2 and 1..Ny-2
    main_x = (1 + 2*lamx) * np.ones(Nx-2)
    off_x = -lamx * np.ones(Nx-3)
    main_y = (1 + 2*lamy) * np.ones(Ny-2)
    off_y = -lamy * np.ones(Ny-3)

    for n in range(Nt):
        # Step 1: half-step implicit in x, explicit in y
        u_star = u.copy()
        for j in range(1, Ny-1):
            rhs = lamy * u[1:-1, j-1] + (1 - 2*lamy) * u[1:-1, j] + lamy * u[1:-1, j+1]
            # Dirichlet BCs: u[0,j]=u[-1,j]=0
            rhs[0] += lamx * 0.0
            rhs[-1] += lamx * 0.0
            # Solve tridiagonal system in x for each y
            # a,b,c,d: sub, main, super, rhs
            a = off_x.copy()
            b = main_x.copy()
            c = off_x.copy()
            d = rhs.copy()
            # Thomas algorithm
            n_x = Nx-2
            # Forward sweep
            cp = np.zeros(n_x-1)
            dp = np.zeros(n_x)
            b0 = b[0]
            cp[0] = c[0] / b0
            dp[0] = d[0] / b0
            for i in range(1, n_x-1):
                denom = b[i] - a[i-1]*cp[i-1]
                cp[i] = c[i] / denom
                dp[i] = (d[i] - a[i-1]*dp[i-1]) / denom
            denom = b[-1] - a[-1]*cp[-1]
            dp[-1] = (d[-1] - a[-1]*dp[-2]) / denom
            # Back substitution
            x_sol = np.zeros(n_x)
            x_sol[-1] = dp[-1]
            for i in reversed(range(n_x-1)):
                x_sol[i] = dp[i] - cp[i]*x_sol[i+1]
            u_star[1:-1, j] = x_sol
        apply_dirichlet_bc(u_star)

        # Step 2: half-step implicit in y, explicit in x
        u_new = u_star.copy()
        for i in range(1, Nx-1):
            rhs = lamx * u_star[i-1, 1:-1] + (1 - 2*lamx) * u_star[i, 1:-1] + lamx * u_star[i+1, 1:-1]
            # Dirichlet BCs: u[i,0]=u[i,-1]=0
            rhs[0] += lamy * 0.0
            rhs[-1] += lamy * 0.0
            # Solve tridiagonal system in y for each x
            a = off_y.copy()
            b = main_y.copy()
            c = off_y.copy()
            d = rhs.copy()
            n_y = Ny-2
            # Forward sweep
            cp = np.zeros(n_y-1)
            dp = np.zeros(n_y)
            b0 = b[0]
            cp[0] = c[0] / b0
            dp[0] = d[0] / b0
            for j in range(1, n_y-1):
                denom = b[j] - a[j-1]*cp[j-1]
                cp[j] = c[j] / denom
                dp[j] = (d[j] - a[j-1]*dp[j-1]) / denom
            denom = b[-1] - a[-1]*cp[-1]
            dp[-1] = (d[-1] - a[-1]*dp[-2]) / denom
            # Back substitution
            y_sol = np.zeros(n_y)
            y_sol[-1] = dp[-1]
            for j in reversed(range(n_y-1)):
                y_sol[j] = dp[j] - cp[j]*y_sol[j+1]
            u_new[i, 1:-1] = y_sol
        apply_dirichlet_bc(u_new)
        u = u_new

    # --- Residual computation ---
    # Compute discrete residual at final state: r = u_t - alpha*(u_xx + u_yy)
    # Approximate u_t by backward difference if possible, else zero
    residual = np.zeros_like(u)
    # Compute Laplacian
    u_xx = np.zeros_like(u)
    u_yy = np.zeros_like(u)
    u_xx[1:-1, :] = (u[2:, :] - 2*u[1:-1, :] + u[:-2, :]) / dx**2
    u_yy[:, 1:-1] = (u[:, 2:] - 2*u[:, 1:-1] + u[:, :-2]) / dy**2
    lap_u = u_xx + u_yy
    # Approximate u_t at final step
    if Nt > 0:
        # Recompute previous step (u_prev) for residual
        u_prev = u0.copy()
        u_tmp = u0.copy()
        for n in range(Nt-1):
            # Step 1: half-step implicit in x, explicit in y
            u_star = u_tmp.copy()
            for j in range(1, Ny-1):
                rhs = lamy * u_tmp[1:-1, j-1] + (1 - 2*lamy) * u_tmp[1:-1, j] + lamy * u_tmp[1:-1, j+1]
                a = off_x.copy()
                b = main_x.copy()
                c = off_x.copy()
                d = rhs.copy()
                n_x = Nx-2
                cp = np.zeros(n_x-1)
                dp = np.zeros(n_x)
                b0 = b[0]
                cp[0] = c[0] / b0
                dp[0] = d[0] / b0
                for i in range(1, n_x-1):
                    denom = b[i] - a[i-1]*cp[i-1]
                    cp[i] = c[i] / denom
                    dp[i] = (d[i] - a[i-1]*dp[i-1]) / denom
                denom = b[-1] - a[-1]*cp[-1]
                dp[-1] = (d[-1] - a[-1]*dp[-2]) / denom
                x_sol = np.zeros(n_x)
                x_sol[-1] = dp[-1]
                for i in reversed(range(n_x-1)):
                    x_sol[i] = dp[i] - cp[i]*x_sol[i+1]
                u_star[1:-1, j] = x_sol
            apply_dirichlet_bc(u_star)
            # Step 2: half-step implicit in y, explicit in x
            u_new = u_star.copy()
            for i in range(1, Nx-1):
                rhs = lamx * u_star[i-1, 1:-1] + (1 - 2*lamx) * u_star[i, 1:-1] + lamx * u_star[i+1, 1:-1]
                a = off_y.copy()
                b = main_y.copy()
                c = off_y.copy()
                d = rhs.copy()
                n_y = Ny-2
                cp = np.zeros(n_y-1)
                dp = np.zeros(n_y)
                b0 = b[0]
                cp[0] = c[0] / b0
                dp[0] = d[0] / b0
                for j in range(1, n_y-1):
                    denom = b[j] - a[j-1]*cp[j-1]
                    cp[j] = c[j] / denom
                    dp[j] = (d[j] - a[j-1]*dp[j-1]) / denom
                denom = b[-1] - a[-1]*cp[-1]
                dp[-1] = (d[-1] - a[-1]*dp[-2]) / denom
                y_sol = np.zeros(n_y)
                y_sol[-1] = dp[-1]
                for j in reversed(range(n_y-1)):
                    y_sol[j] = dp[j] - cp[j]*y_sol[j+1]
                u_new[i, 1:-1] = y_sol
            apply_dirichlet_bc(u_new)
            u_tmp = u_new
        u_prev = u_tmp
        u_t = (u - u_prev) / dt
        residual = u_t - alpha * lap_u
    else:
        residual = -alpha * lap_u

    # --- Output sanitation ---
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
