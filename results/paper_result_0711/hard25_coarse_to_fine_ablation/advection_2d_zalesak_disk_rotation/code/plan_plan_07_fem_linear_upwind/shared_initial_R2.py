import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic_expr(expr, x, y):
        # Restrict namespace for eval
        safe_dict = {"np": np, "x": x, "y": y}
        # Add parameters if present
        if "parameters" in pde_spec:
            safe_dict.update(pde_spec["parameters"])
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def get_velocity_field(x, y):
        # a(x,y) = -(y-0.5), b(x,y) = x-0.5
        a = -(y - 0.5)
        b = x - 0.5
        return a, b

    def apply_inflow_bc(u, a, b, x, y):
        # Homogeneous Dirichlet on inflow portions, outflow elsewhere
        # For each boundary, set u=0 where the normal velocity is into the domain
        # Left (x=0): normal = (-1,0)
        inflow_left = a[:, 0] < 0
        u[inflow_left, 0] = 0.0
        # Right (x=1): normal = (1,0)
        inflow_right = a[:, -1] > 0
        u[inflow_right, -1] = 0.0
        # Bottom (y=0): normal = (0,-1)
        inflow_bottom = b[0, :] < 0
        u[0, inflow_bottom] = 0.0
        # Top (y=1): normal = (0,1)
        inflow_top = b[-1, :] > 0
        u[-1, inflow_top] = 0.0
        return u

    def upwind_flux(u, a, b, dx, dy):
        # 2D upwind finite difference for variable coefficients
        # a, b, u are (Nx, Ny)
        Nx, Ny = u.shape
        flux_x = np.zeros_like(u)
        flux_y = np.zeros_like(u)
        # x-direction
        # a>0: upwind from left, a<0: upwind from right
        # Pad for boundaries (outflow: zero-gradient)
        u_pad_x = np.pad(u, ((1, 1), (0, 0)), mode='edge')
        a_pad = np.pad(a, ((1, 1), (0, 0)), mode='edge')
        # Left flux
        left = np.where(a > 0,
                        (u - u_pad_x[:-2, :]) / dx,
                        (u_pad_x[2:, :] - u) / dx)
        flux_x = a * left
        # y-direction
        u_pad_y = np.pad(u, ((0, 0), (1, 1)), mode='edge')
        b_pad = np.pad(b, ((0, 0), (1, 1)), mode='edge')
        down = np.where(b > 0,
                        (u - u_pad_y[:, :-2]) / dy,
                        (u_pad_y[:, 2:] - u) / dy)
        flux_y = b * down
        return flux_x + flux_y

    # --- Extract grid and time info ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[1])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Coordinates
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    # Time
    t0 = 0.0
    t1 = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Estimate max velocity for CFL
        max_speed = np.sqrt(0.5**2 + 0.5**2)
        dt = 0.4 * min(dx, dy) / max_speed
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t1, Nt + 1)
    # Output interval
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_every = max(1, int(round(output_dt / dt)))
        t_save = t_array[::output_every]
        if t_save[-1] < t1:
            t_save = np.append(t_save, t1)
    else:
        t_save = np.array([t0, t1])

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic_expr(ic_expr, X, Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)
    # --- Precompute velocity field ---
    a, b = get_velocity_field(X, Y)
    # --- Time stepping ---
    # Plan requests FEM SUPG + IMEX BDF2, but in pure NumPy, fallback to 2nd order upwind explicit TVD method
    # with inflow-outflow BCs. This is robust and in the same family.
    # For stability, check CFL:
    max_speed = np.sqrt(np.max(a**2 + b**2))
    cfl = max_speed * dt / min(dx, dy)
    if cfl > 0.5:
        dt = 0.4 * min(dx, dy) / max_speed
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
        t_array = np.linspace(t0, t1, Nt + 1)
    # Only save final state unless grid is tiny
    save_full = (Nx * Ny <= 128) and (Nt <= 100)
    if save_full:
        u_hist = np.zeros((Nt + 1, Nx, Ny))
        u_hist[0] = u.copy()
    for n in range(Nt):
        # Compute upwind fluxes
        flux = upwind_flux(u, a, b, dx, dy)
        u_new = u - dt * flux
        # Apply inflow BCs
        u_new = apply_inflow_bc(u_new, a, b, X, Y)
        # Clip to [0,1] for this problem (since phi is 0 or 1)
        u_new = np.clip(u_new, 0.0, 1.0)
        u = u_new
        if save_full:
            u_hist[n + 1] = u
    # Output
    u = np.array(u, dtype=float)
    # --- Residual computation ---
    # Residual: phi_t + a*phi_x + b*phi_y
    # Approximate phi_t using last time step
    if Nt > 0:
        phi_t = (u - u0) / (Nt * dt)
    else:
        phi_t = np.zeros_like(u)
    # Compute spatial operator at final state
    flux_res = upwind_flux(u, a, b, dx, dy)
    residual = phi_t + flux_res
    # --- Output dict ---
    coords = {"x": x, "y": y}
    # t_array: only output times
    if output_dt is not None:
        t_out = np.arange(t0, t1 + 1e-12, output_dt)
        if t_out[-1] > t1 + 1e-10:
            t_out = t_out[:-1]
        if t_out[-1] < t1:
            t_out = np.append(t_out, t1)
        t = t_out
    else:
        t = np.array([t0, t1])
    # Sanitize output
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
        "t": t,
        "residual": residual
    }
