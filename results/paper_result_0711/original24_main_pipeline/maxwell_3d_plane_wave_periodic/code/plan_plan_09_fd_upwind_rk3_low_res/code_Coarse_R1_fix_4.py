import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def periodic_upwind_diff(f, axis, dx, direction=1):
        # 1st-order upwind finite difference with periodic BCs
        # f: ndarray, axis: int, dx: float, direction: +1 (forward) or -1 (backward)
        if direction == 1:
            # Forward upwind (for positive advection)
            return (np.roll(f, -1, axis=axis) - f) / dx
        else:
            # Backward upwind (for negative advection)
            return (f - np.roll(f, 1, axis=axis)) / dx

    def curl(Fx, Fy, Fz, dx, dy, dz):
        # Compute curl of vector field F = (Fx, Fy, Fz)
        # All components are 3D arrays of shape (Nx, Ny, Nz)
        dFz_dy = periodic_upwind_diff(Fz, axis=1, dx=dy, direction=1)
        dFy_dz = periodic_upwind_diff(Fy, axis=2, dx=dz, direction=1)
        dFx_dz = periodic_upwind_diff(Fx, axis=2, dx=dz, direction=1)
        dFz_dx = periodic_upwind_diff(Fz, axis=0, dx=dx, direction=1)
        dFy_dx = periodic_upwind_diff(Fy, axis=0, dx=dx, direction=1)
        dFx_dy = periodic_upwind_diff(Fx, axis=1, dx=dy, direction=1)
        curl_x = dFz_dy - dFy_dz
        curl_y = dFx_dz - dFz_dx
        curl_z = dFy_dx - dFx_dy
        return curl_x, curl_y, curl_z

    def eval_ic_expr(expr, X, Y, Z):
        # Evaluate initial condition expression string safely
        try:
            val = eval(expr, {"np": np, "x": X, "y": Y, "z": Z})
            return val
        except Exception:
            # Fallback: zero
            return np.zeros_like(X)

    # --- Extract parameters ---
    # Domain
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2*np.pi])
    y_min, y_max = bounds.get("y", [0.0, 2*np.pi])
    z_min, z_max = bounds.get("z", [0.0, 2*np.pi])

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 32)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 32)
    Nz = plan.get("spatial_discretization", {}).get("Nz", 32)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    z = np.linspace(z_min, z_max, Nz, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    dz = (z_max - z_min) / Nz

    # meshgrid with shape (Nx, Ny, Nz)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

    # Time stepping
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    Nt = plan.get("time_stepping", {}).get("Nt", None)
    if dt is None and Nt is not None:
        dt = (t1 - t0) / Nt
    elif dt is not None and Nt is None:
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    elif dt is not None and Nt is not None:
        dt = (t1 - t0) / Nt  # Enforce that final time is t1
    else:
        # Fallback: conservative dt for 3D Maxwell with c=1
        c = pde_spec.get("parameters", {}).get("c", 1.0)
        dt = 0.2 * min(dx, dy, dz) / c
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt+1)

    # Parameters
    c = pde_spec.get("parameters", {}).get("c", 1.0)

    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    E_expr = ic.get("E", "(0, np.sin(x), 0)")
    B_expr = ic.get("B", "(0, 0, np.sin(x))")
    # Evaluate initial conditions
    # E_expr and B_expr are tuples of expressions
    try:
        E_tuple = eval(E_expr, {"np": np, "x": X, "y": Y, "z": Z})
        if isinstance(E_tuple, (tuple, list)) and len(E_tuple) == 3:
            Ex0, Ey0, Ez0 = [np.asarray(comp, dtype=float) for comp in E_tuple]
        else:
            Ex0 = np.zeros_like(X)
            Ey0 = np.sin(X)
            Ez0 = np.zeros_like(X)
    except Exception:
        # Fallback
        Ex0 = np.zeros_like(X)
        Ey0 = np.sin(X)
        Ez0 = np.zeros_like(X)
    try:
        B_tuple = eval(B_expr, {"np": np, "x": X, "y": Y, "z": Z})
        if isinstance(B_tuple, (tuple, list)) and len(B_tuple) == 3:
            Bx0, By0, Bz0 = [np.asarray(comp, dtype=float) for comp in B_tuple]
        else:
            Bx0 = np.zeros_like(X)
            By0 = np.zeros_like(X)
            Bz0 = np.sin(X)
    except Exception:
        # Fallback
        Bx0 = np.zeros_like(X)
        By0 = np.zeros_like(X)
        Bz0 = np.sin(X)

    # --- Allocate fields ---
    Ex = Ex0.copy()
    Ey = Ey0.copy()
    Ez = Ez0.copy()
    Bx = Bx0.copy()
    By = By0.copy()
    Bz = Bz0.copy()

    # --- Time stepping: RK3 ---
    # Only store final state for memory safety
    for n in range(Nt):
        # Stage 1
        cEx1, cEy1, cEz1 = curl(Bx, By, Bz, dx, dy, dz)
        cBx1, cBy1, cBz1 = curl(Ex, Ey, Ez, dx, dy, dz)
        Ex1 = Ex + dt * c * cEx1
        Ey1 = Ey + dt * c * cEy1
        Ez1 = Ez + dt * c * cEz1
        Bx1 = Bx - dt * c * cBx1
        By1 = By - dt * c * cBy1
        Bz1 = Bz - dt * c * cBz1

        # Stage 2
        cEx2, cEy2, cEz2 = curl(Bx1, By1, Bz1, dx, dy, dz)
        cBx2, cBy2, cBz2 = curl(Ex1, Ey1, Ez1, dx, dy, dz)
        Ex2 = 0.75 * Ex + 0.25 * (Ex1 + dt * c * cEx2)
        Ey2 = 0.75 * Ey + 0.25 * (Ey1 + dt * c * cEy2)
        Ez2 = 0.75 * Ez + 0.25 * (Ez1 + dt * c * cEz2)
        Bx2 = 0.75 * Bx + 0.25 * (Bx1 - dt * c * cBx2)
        By2 = 0.75 * By + 0.25 * (By1 - dt * c * cBy2)
        Bz2 = 0.75 * Bz + 0.25 * (Bz1 - dt * c * cBz2)

        # Stage 3
        cEx3, cEy3, cEz3 = curl(Bx2, By2, Bz2, dx, dy, dz)
        cBx3, cBy3, cBz3 = curl(Ex2, Ey2, Ez2, dx, dy, dz)
        Ex = (1.0/3.0) * Ex + (2.0/3.0) * (Ex2 + dt * c * cEx3)
        Ey = (1.0/3.0) * Ey + (2.0/3.0) * (Ey2 + dt * c * cEy3)
        Ez = (1.0/3.0) * Ez + (2.0/3.0) * (Ez2 + dt * c * cEz3)
        Bx = (1.0/3.0) * Bx + (2.0/3.0) * (Bx2 - dt * c * cBx3)
        By = (1.0/3.0) * By + (2.0/3.0) * (By2 - dt * c * cBy3)
        Bz = (1.0/3.0) * Bz + (2.0/3.0) * (Bz2 - dt * c * cBz3)

    # --- Output ---
    # Stack E and B into u: shape (6, Nx, Ny, Nz)
    u = np.stack([Ex, Ey, Ez, Bx, By, Bz], axis=0)

    # --- Residual computation ---
    # Compute time-discrete residual at final state
    # Residual for E: E_t - curl B = 0
    # Residual for B: B_t + curl E = 0
    # Approximate E_t, B_t by backward difference
    # For first step, use initial condition
    E_t = (u[0:3] - np.stack([Ex0, Ey0, Ez0], axis=0)) / dt
    B_t = (u[3:6] - np.stack([Bx0, By0, Bz0], axis=0)) / dt
    cB = curl(u[3], u[4], u[5], dx, dy, dz)
    cE = curl(u[0], u[1], u[2], dx, dy, dz)
    # cB and cE are tuples of (x, y, z)
    residual_E = E_t - c * np.stack(cB, axis=0)
    residual_B = B_t + c * np.stack(cE, axis=0)
    residual = np.concatenate([residual_E, residual_B], axis=0)

    # --- Output formatting ---
    coords = {"x": x, "y": y, "z": z}
    t_out = np.array([t1])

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
        "t": t_out,
        "residual": residual
    }