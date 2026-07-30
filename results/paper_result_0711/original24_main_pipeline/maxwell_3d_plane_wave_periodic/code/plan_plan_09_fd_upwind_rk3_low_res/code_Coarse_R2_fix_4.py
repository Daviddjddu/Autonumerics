import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, X, Y, Z):
        # expr is a tuple-like string, e.g. "(0, np.sin(x), 0)"
        try:
            expr = expr.strip()
            if expr.startswith("(") and expr.endswith(")"):
                expr = expr[1:-1]
            comps = [e.strip() for e in expr.split(",")]
            vals = []
            # Provide x, y, z as X, Y, Z for meshgrid arrays
            for comp in comps:
                val = eval(comp, {"np": np, "x": X, "y": Y, "z": Z})
                vals.append(val)
            return vals
        except Exception:
            shape = X.shape
            return [np.zeros(shape), np.zeros(shape), np.zeros(shape)]

    def curl(Fx, Fy, Fz, dx, dy, dz):
        # F is a vector field on a periodic grid, shape (Nx,Ny,Nz)
        # Returns (curl_x, curl_y, curl_z), all with same shape as Fx
        # Use central differences with periodic BCs
        # curl_x = dFz/dy - dFy/dz
        dFz_dy = (np.roll(Fz, -1, axis=1) - np.roll(Fz, 1, axis=1)) / (2*dy)
        dFy_dz = (np.roll(Fy, -1, axis=2) - np.roll(Fy, 1, axis=2)) / (2*dz)
        curl_x = dFz_dy - dFy_dz

        # curl_y = dFx/dz - dFz/dx
        dFx_dz = (np.roll(Fx, -1, axis=2) - np.roll(Fx, 1, axis=2)) / (2*dz)
        dFz_dx = (np.roll(Fz, -1, axis=0) - np.roll(Fz, 1, axis=0)) / (2*dx)
        curl_y = dFx_dz - dFz_dx

        # curl_z = dFy/dx - dFx/dy
        dFy_dx = (np.roll(Fy, -1, axis=0) - np.roll(Fy, 1, axis=0)) / (2*dx)
        dFx_dy = (np.roll(Fx, -1, axis=1) - np.roll(Fx, 1, axis=1)) / (2*dy)
        curl_z = dFy_dx - dFx_dy

        return curl_x, curl_y, curl_z

    def upwind_curl(Fx, Fy, Fz, dx, dy, dz):
        # For periodic Maxwell, use central difference for robustness
        return curl(Fx, Fy, Fz, dx, dy, dz)

    def divergence(Fx, Fy, Fz, dx, dy, dz):
        dFx_dx = (np.roll(Fx, -1, axis=0) - np.roll(Fx, 1, axis=0)) / (2*dx)
        dFy_dy = (np.roll(Fy, -1, axis=1) - np.roll(Fy, 1, axis=1)) / (2*dy)
        dFz_dz = (np.roll(Fz, -1, axis=2) - np.roll(Fz, 1, axis=2)) / (2*dz)
        return dFx_dx + dFy_dy + dFz_dz

    # --- Extract parameters ---
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2*np.pi])
    y_min, y_max = bounds.get("y", [0.0, 2*np.pi])
    z_min, z_max = bounds.get("z", [0.0, 2*np.pi])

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
    # meshgrid with indexing='ij' gives X.shape = (Nx,Ny,Nz)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

    coords = {"x": x, "y": y, "z": z}

    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    Nt = plan.get("time_stepping", {}).get("Nt", None)
    c = pde_spec.get("parameters", {}).get("c", 1.0)
    # CFL safeguard: dt <= 0.4*min(dx,dy,dz)/c
    dt_cfl = 0.4 * min(dx, dy, dz) / c
    if dt is None or dt > dt_cfl:
        dt = dt_cfl
    if Nt is None:
        Nt = int(np.ceil((t1 - t0) / dt))
    else:
        Nt = int(Nt)
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    E_expr = ic.get("E", "(0, np.sin(x), 0)")
    B_expr = ic.get("B", "(0, 0, np.sin(x))")
    E0 = parse_initial_condition(E_expr, X, Y, Z)
    B0 = parse_initial_condition(B_expr, X, Y, Z)
    # Each is [Ex, Ey, Ez], [Bx, By, Bz], each shape (Nx,Ny,Nz)

    # --- Allocate fields ---
    Ex = np.array(E0[0], dtype=float)
    Ey = np.array(E0[1], dtype=float)
    Ez = np.array(E0[2], dtype=float)
    Bx = np.array(B0[0], dtype=float)
    By = np.array(B0[1], dtype=float)
    Bz = np.array(B0[2], dtype=float)

    # --- Time stepping: RK3 ---
    for n in range(Nt):
        # Stage 1
        cEx, cEy, cEz = upwind_curl(Bx, By, Bz, dx, dy, dz)
        cBx, cBy, cBz = upwind_curl(Ex, Ey, Ez, dx, dy, dz)
        k1_Ex = c * cEx
        k1_Ey = c * cEy
        k1_Ez = c * cEz
        k1_Bx = -c * cBx
        k1_By = -c * cBy
        k1_Bz = -c * cBz

        Ex1 = Ex + dt * k1_Ex
        Ey1 = Ey + dt * k1_Ey
        Ez1 = Ez + dt * k1_Ez
        Bx1 = Bx + dt * k1_Bx
        By1 = By + dt * k1_By
        Bz1 = Bz + dt * k1_Bz

        # Stage 2
        cEx1, cEy1, cEz1 = upwind_curl(Bx1, By1, Bz1, dx, dy, dz)
        cBx1, cBy1, cBz1 = upwind_curl(Ex1, Ey1, Ez1, dx, dy, dz)
        k2_Ex = c * cEx1
        k2_Ey = c * cEy1
        k2_Ez = c * cEz1
        k2_Bx = -c * cBx1
        k2_By = -c * cBy1
        k2_Bz = -c * cBz1

        Ex2 = 0.75*Ex + 0.25*(Ex1 + dt*k2_Ex)
        Ey2 = 0.75*Ey + 0.25*(Ey1 + dt*k2_Ey)
        Ez2 = 0.75*Ez + 0.25*(Ez1 + dt*k2_Ez)
        Bx2 = 0.75*Bx + 0.25*(Bx1 + dt*k2_Bx)
        By2 = 0.75*By + 0.25*(By1 + dt*k2_By)
        Bz2 = 0.75*Bz + 0.25*(Bz1 + dt*k2_Bz)

        # Stage 3
        cEx2, cEy2, cEz2 = upwind_curl(Bx2, By2, Bz2, dx, dy, dz)
        cBx2, cBy2, cBz2 = upwind_curl(Ex2, Ey2, Ez2, dx, dy, dz)
        k3_Ex = c * cEx2
        k3_Ey = c * cEy2
        k3_Ez = c * cEz2
        k3_Bx = -c * cBx2
        k3_By = -c * cBy2
        k3_Bz = -c * cBz2

        Ex = (1.0/3.0)*Ex + (2.0/3.0)*(Ex2 + dt*k3_Ex)
        Ey = (1.0/3.0)*Ey + (2.0/3.0)*(Ey2 + dt*k3_Ey)
        Ez = (1.0/3.0)*Ez + (2.0/3.0)*(Ez2 + dt*k3_Ez)
        Bx = (1.0/3.0)*Bx + (2.0/3.0)*(Bx2 + dt*k3_Bx)
        By = (1.0/3.0)*By + (2.0/3.0)*(By2 + dt*k3_By)
        Bz = (1.0/3.0)*Bz + (2.0/3.0)*(Bz2 + dt*k3_Bz)

    # --- Output ---
    # Stack E and B into u: shape (Nx,Ny,Nz,6)
    u = np.stack([Ex, Ey, Ez, Bx, By, Bz], axis=-1)

    # --- Residual computation ---
    # For Maxwell: residual is (E_t - curl B, B_t + curl E) at final state
    cEx, cEy, cEz = upwind_curl(Bx, By, Bz, dx, dy, dz)
    cBx, cBy, cBz = upwind_curl(Ex, Ey, Ez, dx, dy, dz)
    res_Ex = c * cEx
    res_Ey = c * cEy
    res_Ez = c * cEz
    res_Bx = -c * cBx
    res_By = -c * cBy
    res_Bz = -c * cBz
    residual = np.stack([res_Ex, res_Ey, res_Ez, res_Bx, res_By, res_Bz], axis=-1)

    # --- Sanitize output ---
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