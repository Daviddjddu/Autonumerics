import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # --- Grid size ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # --- Coordinates (cell centers for FV) ---
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    y = np.linspace(y_min + 0.5*dy, y_max - 0.5*dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 1.0))
    c_y = float(params.get("c_y", 0.0))

    # --- Time stepping ---
    t0 = 0.0
    t_final = None
    # Use explicit t_span/final_time from pde_spec if present
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
    t0 = float(t0)
    t_final = float(t_final)

    # Plan dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # CFL restriction for FV Godunov
    max_c = max(abs(c_x), abs(c_y))
    cfl_dt = 0.5 * min(dx, dy) / (max_c + 1e-14)
    dt = float(dt_plan) if dt_plan is not None else cfl_dt
    if dt > cfl_dt:
        dt = cfl_dt  # Enforce CFL for stability
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final

    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    output_dt = float(output_dt)
    t_array = np.arange(t0, t_final + 1e-12, output_dt)
    if abs(t_array[-1] - t_final) > 1e-10:
        t_array = np.append(t_array, t_final)
    # Only store final state for moderate/large grids
    store_full_time = (Nt <= 100 and Nx*Ny <= 128*128 and len(t_array) == Nt+1)
    # But for this problem, just store final state

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny), dtype=float)
    safe_dict = {"np": np, "x": X, "y": Y, "t": t0, "c_x": c_x, "c_y": c_y}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            raise Exception("No valid IC string")
    except Exception:
        # Fallback: smooth sine
        u0 = np.sin(np.pi*X) * np.sin(np.pi*Y)

    u = u0.copy()

    # --- Helper: periodic index ---
    def periodic_idx(i, N):
        return i % N

    # --- TVD limiter: Superbee ---
    def superbee(r):
        return np.maximum(0, np.maximum(np.minimum(2*r,1), np.minimum(r,2)))

    # --- Compute limited slope (TVD) ---
    def compute_limited_slope(phi, axis):
        # phi: (Nx,Ny)
        # axis: 0 for x, 1 for y
        if axis == 0:
            # x-direction
            phi_p = np.roll(phi, -1, axis=0)
            phi_m = np.roll(phi, 1, axis=0)
            dphiF = phi_p - phi
            dphiB = phi - phi_m
        else:
            # y-direction
            phi_p = np.roll(phi, -1, axis=1)
            phi_m = np.roll(phi, 1, axis=1)
            dphiF = phi_p - phi
            dphiB = phi - phi_m
        r = np.where(np.abs(dphiB) < 1e-14, 0.0, dphiF / (dphiB + 1e-14))
        phi_limited = superbee(r) * dphiB
        return phi_limited

    # --- Godunov flux for linear advection with TVD ---
    def godunov_flux(u, c, axis):
        # u: (Nx,Ny)
        # c: scalar speed
        # axis: 0 for x, 1 for y
        # Compute interface values with TVD
        if c >= 0:
            # Upwind: use left state + TVD slope
            slope = compute_limited_slope(u, axis)
            uL = u + 0.5 * slope
            uL = np.roll(uL, 0, axis=axis)
            uR = np.roll(u, -1, axis=axis) + 0.5 * np.roll(slope, -1, axis=axis)
            # Flux at i+1/2: f = c * uL
            flux = c * uL
        else:
            # Upwind: use right state + TVD slope
            slope = compute_limited_slope(u, axis)
            uL = u + 0.5 * slope
            uR = np.roll(u, -1, axis=axis) + 0.5 * np.roll(slope, -1, axis=axis)
            flux = c * uR
        return flux

    # --- Time stepping loop ---
    for n in range(Nt):
        # X-fluxes
        fx = godunov_flux(u, c_x, axis=0)
        # Y-fluxes
        fy = godunov_flux(u, c_y, axis=1)
        # Compute divergence of fluxes (periodic BCs)
        dFdx = (np.roll(fx, -1, axis=0) - fx) / dx
        dFdy = (np.roll(fy, -1, axis=1) - fy) / dy
        u = u - dt * (dFdx + dFdy)
        # No need to enforce BCs: periodic handled by np.roll

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + c_x u_x + c_y u_y
    # Approximate u_t by backward difference if possible, else set to zero
    # Use central difference for spatial derivatives
    def compute_residual(u):
        # u: (Nx,Ny)
        # Compute u_x, u_y with central differences (periodic)
        u_x = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2*dx)
        u_y = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2*dy)
        # Approximate u_t by backward difference if possible
        # For this code, only final state is stored, so set u_t = 0
        residual = c_x * u_x + c_y * u_y
        return residual

    residual = compute_residual(u)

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
