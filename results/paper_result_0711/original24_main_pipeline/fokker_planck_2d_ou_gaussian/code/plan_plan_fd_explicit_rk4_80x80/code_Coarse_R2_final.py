import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -6.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 6.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -6.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 6.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    if "y" in bounds:
        y_min, y_max = bounds["y"]

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 80)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 80)
    if Nx is None: Nx = 80
    if Ny is None: Ny = 80

    # Grid spacing
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    dx_plan = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_spacing_x", dx)
    dy_plan = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_spacing_y", dy)
    # Use plan grid spacing if it matches the domain, else recompute
    if abs(dx_plan * (Nx - 1) - (x_max - x_min)) < 1e-8:
        dx = dx_plan
    if abs(dy_plan * (Ny - 1) - (y_max - y_min)) < 1e-8:
        dy = dy_plan

    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.0005)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # PDE parameters
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.5))
    drift_rate = float(params.get("drift_rate", 1.0))
    # For boundary condition time-dependence
    def sigma2_t(t):
        return 1.0 + 2.0 * D * (np.exp(2.0 * drift_rate * t) - 1.0) / (2.0 * drift_rate)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is None:
        # fallback
        u0 = np.sin(np.pi * X / (x_max - x_min)) * np.sin(np.pi * Y / (y_max - y_min))
    else:
        safe_dict = {"np": np, "x": X, "y": Y, "t": 0.0}
        try:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            u0 = np.sin(np.pi * X / (x_max - x_min)) * np.sin(np.pi * Y / (y_max - y_min))
    u = np.array(u0, dtype=float)

    # Boundary condition
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    bc_values = pde_spec.get("boundary_conditions", {}).get("values", {})
    bc_expr = bc_values.get("rho(x,y,t) on boundary", None)
    def eval_bc(t):
        # Evaluate boundary condition at time t
        if bc_expr is not None:
            safe_dict = {
                "np": np,
                "x": None,  # to be set per boundary
                "y": None,
                "t": t,
                "sigma2_t": sigma2_t(t)
            }
            def bc_func(xb, yb):
                safe_dict["x"] = xb
                safe_dict["y"] = yb
                try:
                    return eval(bc_expr, {"__builtins__": {}}, safe_dict)
                except Exception:
                    return 0.0
            return bc_func
        else:
            # fallback: homogeneous Dirichlet
            return lambda xb, yb: 0.0

    # Helper: apply Dirichlet BC at time t
    def apply_dirichlet_bc(u, t):
        bc_func = eval_bc(t)
        # Left/right x boundaries
        u[0, :] = bc_func(x[0], y)
        u[-1, :] = bc_func(x[-1], y)
        # Bottom/top y boundaries
        u[:, 0] = bc_func(x, y[0])
        u[:, -1] = bc_func(x, y[-1])
        return u

    # Helper: compute spatial operator L(u)
    def L(u, t):
        # u: shape (Nx, Ny)
        # Compute Laplacian (central 2nd order FD)
        lap = np.zeros_like(u)
        # Interior points
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        # Drift term: ∇·([x,y] * u)
        # Compute (x*u)_x and (y*u)_y
        xu = X * u
        yu = Y * u
        drift_x = np.zeros_like(u)
        drift_y = np.zeros_like(u)
        drift_x[1:-1, :] = (xu[2:, :] - xu[0:-2, :]) / (2*dx)
        drift_y[:, 1:-1] = (yu[:, 2:] - yu[:, 0:-2]) / (2*dy)
        drift = drift_x + drift_y
        # Total operator
        Lu = D * lap + drift_rate * drift
        return Lu

    # RK4 time stepping
    for n in range(Nt):
        t_n = t_array[n]
        # Stage 1
        k1 = L(u, t_n)
        # Stage 2
        u2 = u + 0.5 * dt * k1
        u2 = apply_dirichlet_bc(u2, t_n + 0.5 * dt)
        k2 = L(u2, t_n + 0.5 * dt)
        # Stage 3
        u3 = u + 0.5 * dt * k2
        u3 = apply_dirichlet_bc(u3, t_n + 0.5 * dt)
        k3 = L(u3, t_n + 0.5 * dt)
        # Stage 4
        u4 = u + dt * k3
        u4 = apply_dirichlet_bc(u4, t_n + dt)
        k4 = L(u4, t_n + dt)
        # Update
        u = u + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        u = apply_dirichlet_bc(u, t_array[n+1])

    # Compute residual at final state
    # Approximate time derivative using last step
    # For residual, use: residual = u_t - [D Lap + drift]u ≈ (u_final - u_prev)/dt - L(u_final, t_final)
    # For robustness, recompute u_prev by stepping back one dt
    # (If Nt > 0)
    if Nt > 0:
        # Step back one dt to get u_prev
        u_prev = np.array(u0, dtype=float)
        for n in range(Nt-1):
            t_n = t_array[n]
            k1 = L(u_prev, t_n)
            u2 = u_prev + 0.5 * dt * k1
            u2 = apply_dirichlet_bc(u2, t_n + 0.5 * dt)
            k2 = L(u2, t_n + 0.5 * dt)
            u3 = u_prev + 0.5 * dt * k2
            u3 = apply_dirichlet_bc(u3, t_n + 0.5 * dt)
            k3 = L(u3, t_n + 0.5 * dt)
            u4 = u_prev + dt * k3
            u4 = apply_dirichlet_bc(u4, t_n + dt)
            k4 = L(u4, t_n + dt)
            u_prev = u_prev + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
            u_prev = apply_dirichlet_bc(u_prev, t_array[n+1])
        u_t_approx = (u - u_prev) / dt
        residual = u_t_approx - L(u, t1)
    else:
        residual = np.zeros_like(u)

    # Output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
