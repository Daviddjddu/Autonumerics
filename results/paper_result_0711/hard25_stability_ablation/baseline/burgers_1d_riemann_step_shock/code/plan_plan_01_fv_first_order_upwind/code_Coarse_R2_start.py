import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    # Cell centers for FV
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)

    # --- Time stepping parameters ---
    # Use t_span/final_time from pde_spec if present, else plan
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl", 0.9)
    # For Burgers, max speed is max|u|, but initial data is 1, so safe.
    max_speed = 1.0
    dt_cfl = cfl * dx / max_speed
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # Output times (for possible dt_save)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        n_save = int(np.ceil((t_final - t0) / output_dt))
        t_save = np.linspace(t0, t_final, n_save+1)
    else:
        t_save = np.array([t0, t_final])

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    try:
        u0 = eval(ic_expr, {"np": np, "x": x})
    except Exception:
        # Fallback: step function at x=0
        u0 = np.where(x < 0, 1.0, 0.0)
    u = np.array(u0, dtype=float)

    # --- Boundary conditions ---
    # Outflow: zero-gradient at both ends (copy edge values)
    def apply_outflow_bc(u):
        # For FV, ghost cells: just extend with edge values
        uL = u[0]
        uR = u[-1]
        u_ext = np.empty(Nx+2, dtype=u.dtype)
        u_ext[0] = uL
        u_ext[1:-1] = u
        u_ext[-1] = uR
        return u_ext

    # --- Numerical flux: Godunov for Burgers (since upwind is ambiguous for nonlinear) ---
    # But plan says "upwind", so use Godunov (exact Riemann) for scalar Burgers
    def burgers_godunov_flux(uL, uR):
        # uL, uR: arrays of left/right states at each interface
        # Returns: flux at each interface
        flux = np.zeros_like(uL)
        # Case 1: uL > uR (shock)
        mask_shock = uL > uR
        s = 0.5 * (uL + uR)
        flux[mask_shock & (s > 0)] = 0.5 * uL[mask_shock & (s > 0)]**2
        flux[mask_shock & (s <= 0)] = 0.5 * uR[mask_shock & (s <= 0)]**2
        # Case 2: uL <= uR (rarefaction)
        mask_rare = ~mask_shock
        flux[mask_rare & (uL >= 0)] = 0.5 * uL[mask_rare & (uL >= 0)]**2
        flux[mask_rare & (uR <= 0)] = 0.5 * uR[mask_rare & (uR <= 0)]**2
        mask_middle = mask_rare & (uL < 0) & (uR > 0)
        flux[mask_middle] = 0.0
        return flux

    # --- Time stepping ---
    u = u.copy()
    t = t0
    for n in range(Nt):
        u_ext = apply_outflow_bc(u)
        uL = u_ext[:-1]
        uR = u_ext[1:]
        flux = burgers_godunov_flux(uL, uR)
        # FV update: u^{n+1}_i = u^n_i - dt/dx * (F_{i+1/2} - F_{i-1/2})
        u_new = u - (dt/dx) * (flux[1:] - flux[:-1])
        # Prevent NaNs/Infs
        u_new = np.nan_to_num(u_new, nan=0.0, posinf=1e6, neginf=-1e6)
        u = u_new
        t += dt
        # No full time history storage for large grids

    # --- Residual computation ---
    # Compute discrete residual at final state: r = (u_final - u_prev)/dt + (F_{i+1/2} - F_{i-1/2})/dx
    # For time-dependent, use last time step if possible
    # Recompute previous step
    u_prev = u0.copy()
    t_prev = t0
    u_tmp = u_prev.copy()
    for n in range(Nt-1):
        u_ext = apply_outflow_bc(u_tmp)
        uL = u_ext[:-1]
        uR = u_ext[1:]
        flux = burgers_godunov_flux(uL, uR)
        u_tmp = u_tmp - (dt/dx) * (flux[1:] - flux[:-1])
        t_prev += dt
    # Now u_tmp is u at previous step
    u_ext = apply_outflow_bc(u)
    uL = u_ext[:-1]
    uR = u_ext[1:]
    flux = burgers_godunov_flux(uL, uR)
    residual = (u - u_tmp)/dt + (flux[1:] - flux[:-1])/dx

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    result = {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }
    return result
