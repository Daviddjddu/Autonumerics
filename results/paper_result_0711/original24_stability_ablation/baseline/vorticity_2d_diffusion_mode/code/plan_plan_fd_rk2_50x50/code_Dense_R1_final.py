import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: parse domain and grid ---
    def get_domain_and_grid(pde_spec, plan):
        # Bounds
        x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
        x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
        y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
        y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
        # Grid sizes
        Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
        Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
        # 1D coordinates
        x = np.linspace(x_min, x_max, Nx, endpoint=False)
        y = np.linspace(y_min, y_max, Ny, endpoint=False)
        dx = (x_max - x_min) / Nx
        dy = (y_max - y_min) / Ny
        return x, y, dx, dy, Nx, Ny

    # --- Helper: parse time stepping ---
    def get_time_stepping(pde_spec, plan):
        # Use explicit t_span/final_time from pde_spec if present
        t0 = 0.0
        t_final = 1.0
        if "t_span" in pde_spec and pde_spec["t_span"] is not None:
            t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
        elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
            t_final = float(pde_spec["final_time"])
        elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
            t_final = float(plan["time_stepping"]["t_final"])
        # dt and Nt
        dt = plan.get("time_stepping", {}).get("dt", None)
        Nt = plan.get("time_stepping", {}).get("Nt", None)
        return t0, t_final, dt, Nt

    # --- Helper: evaluate initial condition ---
    def eval_initial_condition(expr, x, y, parameters):
        try:
            X, Y = np.meshgrid(x, y, indexing='ij')
            local_dict = {"np": np, "x": X, "y": Y}
            local_dict.update(parameters)
            ic = eval(expr, {"__builtins__": {}}, local_dict)
            ic = np.asarray(ic, dtype=float)
            if ic.shape != (len(x), len(y)):
                raise ValueError("Initial condition shape mismatch.")
            return ic
        except Exception:
            # Fallback: smooth mode
            X, Y = np.meshgrid(x, y, indexing='ij')
            return np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Helper: Laplacian with periodic BCs, 2D, 2nd order ---
    def laplacian_periodic(u, dx, dy):
        # u: (Nx, Ny)
        lap = (
            (np.roll(u, 1, axis=0) - 2*u + np.roll(u, -1, axis=0)) / dx**2 +
            (np.roll(u, 1, axis=1) - 2*u + np.roll(u, -1, axis=1)) / dy**2
        )
        return lap

    # --- Parse domain, grid, time ---
    x, y, dx, dy, Nx, Ny = get_domain_and_grid(pde_spec, plan)
    t0, t_final, dt_plan, Nt_plan = get_time_stepping(pde_spec, plan)
    nu = pde_spec.get("parameters", {}).get("nu", 0.05)

    # --- Stability: check dt ---
    # Diffusion CFL: dt <= 0.2 * min(dx^2, dy^2) / nu for explicit
    dx2 = dx*dx
    dy2 = dy*dy
    dt_cfl = 0.2 * min(dx2, dy2) / max(nu, 1e-14)
    dt = dt_plan if dt_plan is not None else dt_cfl
    if dt > dt_cfl:
        dt = dt_cfl  # Reduce dt for stability
    # Compute Nt to land exactly on t_final
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to hit t_final exactly
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    parameters = pde_spec.get("parameters", {})
    if ic_expr is not None:
        u0 = eval_initial_condition(ic_expr, x, y, parameters)
    else:
        X, Y = np.meshgrid(x, y, indexing='ij')
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Time stepping: RK2 (Heun's method) ---
    u = u0.copy()
    for n in range(Nt):
        # Stage 1
        lap_u = laplacian_periodic(u, dx, dy)
        k1 = nu * lap_u
        u1 = u + dt * k1
        # Stage 2
        lap_u1 = laplacian_periodic(u1, dx, dy)
        k2 = nu * lap_u1
        # Heun's update
        u = u + (dt/2) * (k1 + k2)

    # --- Residual at final state ---
    # Residual: omega_t - nu*(omega_xx + omega_yy) ≈ (u_final - u_prev)/dt - nu*lap(u_final)
    # For last step, approximate time derivative with backward difference
    # Recompute u_prev (one step back) for residual
    u_prev = u0.copy()
    for n in range(Nt-1):
        lap_u = laplacian_periodic(u_prev, dx, dy)
        k1 = nu * lap_u
        u1 = u_prev + dt * k1
        lap_u1 = laplacian_periodic(u1, dx, dy)
        k2 = nu * lap_u1
        u_prev = u_prev + (dt/2) * (k1 + k2)
    # Now u_prev is at t = t_final - dt, u is at t_final
    lap_u_final = laplacian_periodic(u, dx, dy)
    residual = (u - u_prev) / dt - nu * lap_u_final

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
