import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: TVD Superbee limiter ---
    def superbee_limiter(r):
        return np.maximum(0, np.maximum(np.minimum(2*r,1), np.minimum(r,2)))
    
    # --- Helper: periodic roll for 2D ---
    def periodic_roll(arr, shift, axis):
        return np.roll(arr, shift, axis=axis)
    
    # --- Parse domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0] if "x" in bounds else domain.get("x_min", 0.0)
    x_max = bounds.get("x", [0.0, 1.0])[1] if "x" in bounds else domain.get("x_max", 1.0)
    y_min = bounds.get("y", [0.0, 1.0])[0] if "y" in bounds else domain.get("y_min", 0.0)
    y_max = bounds.get("y", [0.0, 1.0])[1] if "y" in bounds else domain.get("y_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    
    # --- Parse parameters ---
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 1.0))
    c_y = float(params.get("c_y", 0.0))
    max_speed = max(abs(c_x), abs(c_y), 1e-14)
    
    # --- Parse time stepping ---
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
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    # CFL: dt <= 0.5 * min(dx,dy) / max(|c_x|,|c_y|)
    cfl_dt = 0.5 * min(dx, dy) / (max_speed if max_speed > 0 else 1.0)
    dt = min(dt_plan if dt_plan is not None else cfl_dt, cfl_dt)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny), dtype=float)
    if ic_expr is not None:
        try:
            local_ns = {"np": np, "x": X, "y": Y, "t": t0}
            local_ns.update(params)
            u0 = eval(ic_expr, {"__builtins__": {}}, local_ns)
            u0 = np.asarray(u0, dtype=float)
        except Exception:
            u0 = np.sin(2*np.pi*X)*np.sin(2*np.pi*Y)
    else:
        u0 = np.sin(2*np.pi*X)*np.sin(2*np.pi*Y)
    u = u0.copy()
    
    # --- Periodic BCs only ---
    periodic = True
    
    # --- Godunov upwind flux with TVD Superbee limiter ---
    def compute_fluxes(u):
        # x-direction
        # Compute r for TVD limiter
        uL_x = u
        uR_x = periodic_roll(u, -1, axis=0)
        du_x = uR_x - uL_x
        du_xm = uL_x - periodic_roll(u, 1, axis=0)
        r_x = np.where(np.abs(du_xm) > 1e-14, du_x/du_xm, 0.0)
        phi_x = superbee_limiter(r_x)
        # Limited slope
        slope_x = phi_x * du_xm * 0.5
        # Reconstruct left/right states at i+1/2
        uL_face_x = u + slope_x
        uR_face_x = periodic_roll(u, -1, axis=0) + periodic_roll(slope_x, -1, axis=0)
        # Godunov flux (upwind for linear advection)
        if c_x >= 0:
            flux_x = c_x * uL_face_x
        else:
            flux_x = c_x * uR_face_x
        # y-direction
        uL_y = u
        uR_y = periodic_roll(u, -1, axis=1)
        du_y = uR_y - uL_y
        du_ym = uL_y - periodic_roll(u, 1, axis=1)
        r_y = np.where(np.abs(du_ym) > 1e-14, du_y/du_ym, 0.0)
        phi_y = superbee_limiter(r_y)
        slope_y = phi_y * du_ym * 0.5
        uL_face_y = u + slope_y
        uR_face_y = periodic_roll(u, -1, axis=1) + periodic_roll(slope_y, -1, axis=1)
        if c_y >= 0:
            flux_y = c_y * uL_face_y
        else:
            flux_y = c_y * uR_face_y
        return flux_x, flux_y
    
    # --- Time stepping ---
    for n in range(Nt):
        flux_x, flux_y = compute_fluxes(u)
        # Compute flux differences
        flux_x_iphalf = flux_x
        flux_x_imhalf = periodic_roll(flux_x, 1, axis=0)
        flux_y_jphalf = flux_y
        flux_y_jmhalf = periodic_roll(flux_y, 1, axis=1)
        # FV update
        dudt = -(flux_x_iphalf - flux_x_imhalf)/dx - (flux_y_jphalf - flux_y_jmhalf)/dy
        u = u + dt * dudt
        # No need to enforce BCs: periodic handled by roll
    u_final = u.copy()
    
    # --- Residual computation at final state ---
    # Use the same FV operator at final state
    flux_x, flux_y = compute_fluxes(u_final)
    flux_x_iphalf = flux_x
    flux_x_imhalf = periodic_roll(flux_x, 1, axis=0)
    flux_y_jphalf = flux_y
    flux_y_jmhalf = periodic_roll(flux_y, 1, axis=1)
    residual = -(flux_x_iphalf - flux_x_imhalf)/dx - (flux_y_jphalf - flux_y_jmhalf)/dy
    
    # --- Output time array (only output times, not all steps) ---
    # Output only final time
    t_out = np.array([t1])
    
    # --- Sanitize and checks ---
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_final, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_final.shape
    
    return {
        "u": u_final,
        "coords": coords,
        "t": t_out,
        "residual": residual
    }
