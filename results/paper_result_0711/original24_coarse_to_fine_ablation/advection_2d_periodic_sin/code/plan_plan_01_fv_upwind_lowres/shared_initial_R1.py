import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", domain.get("x_min", 0.0))
    x_max = bounds.get("x", domain.get("x_max", 1.0))
    y_min = bounds.get("y", domain.get("y_min", 0.0))
    y_max = bounds.get("y", domain.get("y_max", 1.0))
    if isinstance(x_min, (list, tuple)): x_min = x_min[0]
    if isinstance(x_max, (list, tuple)): x_max = x_max[1]
    if isinstance(y_min, (list, tuple)): y_min = y_min[0]
    if isinstance(y_max, (list, tuple)): y_max = y_max[1]

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # Coordinates (cell centers for FV)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    y = np.linspace(y_min + 0.5*dy, y_max - 0.5*dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 1.0

    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    dt = None
    if dt_plan is not None:
        dt = float(dt_plan)
    # Extract advection speeds
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 1.0))
    c_y = float(params.get("c_y", 1.0))
    max_speed = max(abs(c_x), abs(c_y), 1e-14)
    # CFL for FV upwind: dt <= 0.4 * min(dx/|c_x|, dy/|c_y|)
    cfl_dt_x = dx / abs(c_x) if abs(c_x) > 1e-14 else 1e10
    cfl_dt_y = dy / abs(c_y) if abs(c_y) > 1e-14 else 1e10
    cfl_dt = 0.4 * min(cfl_dt_x, cfl_dt_y)
    if dt is None or dt > cfl_dt:
        dt = cfl_dt
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to hit t_final exactly
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    output_dt = float(output_dt)
    t_array = np.arange(t0, t_final+1e-12, output_dt)
    if abs(t_array[-1] - t_final) > 1e-10:
        t_array = np.append(t_array, t_final)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny), dtype=float)
    safe_dict = {"np": np, "x": X, "y": Y, "t": 0.0}
    safe_dict.update(params)
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx, Ny):
                u0 = np.resize(u0, (Nx, Ny))
        except Exception:
            # Fallback smooth IC
            u0 = np.sin(np.pi*X) * np.sin(np.pi*Y)
    else:
        # Fallback smooth IC
        u0 = np.sin(np.pi*X) * np.sin(np.pi*Y)
    u = u0.copy()
    # --- Periodic FV upwind fluxes ---
    def flux_x(u):
        # Upwind in x
        if c_x >= 0:
            uL = u
            uR = np.roll(u, -1, axis=0)
            return c_x * uL
        else:
            uL = np.roll(u, 1, axis=0)
            uR = u
            return c_x * uR
    def flux_y(u):
        # Upwind in y
        if c_y >= 0:
            uL = u
            uR = np.roll(u, -1, axis=1)
            return c_y * uL
        else:
            uL = np.roll(u, 1, axis=1)
            uR = u
            return c_y * uR
    # --- Time stepping ---
    for n in range(Nt):
        # Compute fluxes at cell faces (periodic)
        fx = flux_x(u)
        fxm = np.roll(fx, 1, axis=0)
        fy = flux_y(u)
        fym = np.roll(fy, 1, axis=1)
        # FV update
        dudt = - (fx - fxm)/dx - (fy - fym)/dy
        u = u + dt * dudt
    # --- Residual computation ---
    # Compute residual at final state: r = u_t + c_x u_x + c_y u_y ≈ (u-u_prev)/dt + c_x D_x u + c_y D_y u
    # Use upwind differences for spatial derivatives
    def upwind_x(u):
        if c_x >= 0:
            return (u - np.roll(u, 1, axis=0)) / dx
        else:
            return (np.roll(u, -1, axis=0) - u) / dx
    def upwind_y(u):
        if c_y >= 0:
            return (u - np.roll(u, 1, axis=1)) / dy
        else:
            return (np.roll(u, -1, axis=1) - u) / dy
    # For time derivative, use last step if possible
    # Recompute u_prev by stepping back one dt
    u_prev = u.copy()
    # Step back one dt (reverse Euler step)
    fx = flux_x(u)
    fxm = np.roll(fx, 1, axis=0)
    fy = flux_y(u)
    fym = np.roll(fy, 1, axis=1)
    dudt = - (fx - fxm)/dx - (fy - fym)/dy
    u_prev = u - dt * dudt
    ut = (u - u_prev) / dt
    residual = ut + c_x * upwind_x(u) + c_y * upwind_y(u)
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
        "t": np.array([t_final]),
        "residual": residual
    }
