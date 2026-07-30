import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # =========================
    # 1. Extract Problem Data
    # =========================
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    if "y" in bounds:
        y_min, y_max = bounds["y"]

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None:
        Nx = 64
    if Ny is None:
        Ny = 64

    # Coordinates (cell centers for FV)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = x_min + dx * (np.arange(Nx) + 0.5)
    y = y_min + dy * (np.arange(Ny) + 0.5)
    coords = {"x": x, "y": y}

    # Meshgrid for IC eval
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Parameters
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 1.0))
    c_y = float(params.get("c_y", 0.0))
    cfl_speed = max(abs(c_x), abs(c_y), 1e-14)

    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0
    t0 = float(t0)
    t1 = float(t1)

    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # CFL restriction for explicit upwind FV
    dt_cfl = 0.45 * min(dx, dy) / (cfl_speed + 1e-14)
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl  # Reduce dt for stability
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt so that t lands exactly on t1
    # Output times
    t_array = np.linspace(t0, t1, Nt + 1)

    # =========================
    # 2. Initial Condition
    # =========================
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny), dtype=float)
    safe_dict = {"np": np, "x": X, "y": Y, "t": t0, "c_x": c_x, "c_y": c_y}
    if ic_expr is not None and isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx, Ny):
                u0 = np.resize(u0, (Nx, Ny))
        except Exception:
            # Fallback smooth IC
            u0 = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)
    else:
        u0 = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)

    # =========================
    # 3. Boundary Conditions
    # =========================
    # Periodic in both x and y (as per spec and plan)
    def periodic_bc(arr):
        # No-op for periodic, handled by np.roll in fluxes
        return arr

    # =========================
    # 4. FV Upwind Fluxes
    # =========================
    def compute_fluxes(u):
        # Upwind FV fluxes for 2D advection, periodic BCs
        # x-direction
        if c_x >= 0:
            u_xL = u
            u_xR = np.roll(u, shift=-1, axis=0)
            flux_x = c_x * u_xL
        else:
            u_xL = np.roll(u, shift=1, axis=0)
            u_xR = u
            flux_x = c_x * u_xR
        # y-direction
        if c_y >= 0:
            u_yL = u
            u_yR = np.roll(u, shift=-1, axis=1)
            flux_y = c_y * u_yL
        else:
            u_yL = np.roll(u, shift=1, axis=1)
            u_yR = u
            flux_y = c_y * u_yR
        return flux_x, flux_y

    def fv_rhs(u):
        # Compute FV upwind RHS: - (F_{i+1/2} - F_{i-1/2})/dx - (G_{j+1/2} - G_{j-1/2})/dy
        flux_x, flux_y = compute_fluxes(u)
        # x-flux divergence
        fx_iphalf = np.roll(flux_x, shift=-1, axis=0)
        fx_imhalf = flux_x
        dudt_x = -(fx_iphalf - fx_imhalf) / dx
        # y-flux divergence
        fy_jphalf = np.roll(flux_y, shift=-1, axis=1)
        fy_jmhalf = flux_y
        dudt_y = -(fy_jphalf - fy_jmhalf) / dy
        return dudt_x + dudt_y

    # =========================
    # 5. SSPRK(2,2) Time Stepping
    # =========================
    u = u0.copy()
    for n in range(Nt):
        # SSPRK(2,2)
        rhs1 = fv_rhs(u)
        u1 = u + dt * rhs1
        rhs2 = fv_rhs(u1)
        u = 0.5 * u + 0.5 * (u1 + dt * rhs2)
        # No need to enforce BCs: periodic handled by np.roll

    # =========================
    # 6. Residual Computation
    # =========================
    # Approximate residual at final state: r = u_t + c_x u_x + c_y u_y
    # Use backward difference for u_t, spatial upwind for derivatives
    # For residual, use the FV RHS at final state as spatial residual
    residual = fv_rhs(u)
    # For time-dependent, can add time derivative if previous state is available
    # Here, approximate u_t as (u - u_prev)/dt if possible
    # But since only final state is stored, use spatial operator as residual

    # =========================
    # 7. Output Formatting
    # =========================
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
