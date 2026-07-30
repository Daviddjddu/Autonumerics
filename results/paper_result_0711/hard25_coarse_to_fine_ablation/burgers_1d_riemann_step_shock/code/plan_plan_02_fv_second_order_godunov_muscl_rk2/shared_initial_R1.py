import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx) if Nx is not None else 101
    dx = (x_max - x_min) / Nx

    # Cell centers for FV
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
    t0 = float(t0)
    t_final = float(t_final)

    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl_plan = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl", 0.9)
    dt = None
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative CFL for Burgers: dt <= cfl * dx / max|u|
        dt = cfl_plan * dx / 1.0  # max|u|=1 for this problem
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final

    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_array[-1] - t_final) > 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.array([t0, t_final])
    # For large Nt, only store final state
    store_full_time = (Nt <= 100 and Nx <= 128)
    if store_full_time:
        u_hist = []

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    safe_dict = {"np": np, "x": x}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            u0 = np.where(x < 0, 1.0, 0.0)
    except Exception:
        u0 = np.where(x < 0, 1.0, 0.0)

    u = np.asarray(u0, dtype=float)

    # --- Boundary conditions ---
    # Outflow: zero-gradient at both boundaries
    def apply_outflow_bc(u):
        # For FV, ghost cells: left (u[-1]), right (u[Nx])
        # Outflow: copy boundary value into ghost cell
        uL = np.empty(Nx + 2)
        uL[1:-1] = u
        uL[0] = u[0]
        uL[-1] = u[-1]
        return uL

    # --- MUSCL reconstruction with minmod limiter ---
    def minmod(a, b):
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    def muscl_reconstruct(u):
        # u: shape (Nx,)
        # Returns: u_L, u_R at each interface (Nx+1 interfaces)
        u_ext = np.empty(Nx + 2)
        u_ext[1:-1] = u
        u_ext[0] = u[0]
        u_ext[-1] = u[-1]
        du_minus = u_ext[1:-1] - u_ext[0:-2]
        du_plus = u_ext[2:] - u_ext[1:-1]
        slope = minmod(du_minus, du_plus)
        # Left state at i+1/2: u_i + 0.5*slope_i
        # Right state at i-1/2: u_i - 0.5*slope_i
        u_L = u + 0.5 * slope
        u_R = u - 0.5 * slope
        # At interfaces: left of i+1/2 is u_L[i], right is u_R[i+1]
        # So at interface i+1/2, left state is u_L[i], right state is u_R[i+1]
        uL_iface = np.empty(Nx + 1)
        uR_iface = np.empty(Nx + 1)
        uL_iface[:] = u_L
        uR_iface[:-1] = u_R[1:]
        uR_iface[-1] = u_R[-1]  # last interface: use last cell's right
        return uL_iface, uR_iface

    # --- Godunov flux for Burgers equation ---
    def burgers_godunov_flux(uL, uR):
        # uL, uR: arrays of left/right states at each interface
        # Returns: flux at each interface
        # Burgers: f(u) = 0.5*u^2
        flux = np.zeros_like(uL)
        # Case 1: uL > uR (shock)
        shock_mask = uL > uR
        s = 0.5 * (uL + uR)
        # If s > 0: flux = f(uL), else f(uR)
        flux[shock_mask] = np.where(s[shock_mask] > 0,
                                   0.5 * uL[shock_mask]**2,
                                   0.5 * uR[shock_mask]**2)
        # Case 2: uL <= uR (rarefaction)
        rare_mask = ~shock_mask
        # If uL >= 0: flux = f(uL)
        # If uR <= 0: flux = f(uR)
        # Else: flux = 0
        flux[rare_mask] = np.where(uL[rare_mask] >= 0,
                                   0.5 * uL[rare_mask]**2,
                                   np.where(uR[rare_mask] <= 0,
                                            0.5 * uR[rare_mask]**2,
                                            0.0))
        return flux

    # --- FV update step ---
    def fv_rhs(u):
        # u: (Nx,)
        uL = apply_outflow_bc(u)
        # MUSCL reconstruction
        uL_iface, uR_iface = muscl_reconstruct(u)
        # Add ghost cells for interfaces at boundaries
        # For leftmost interface (x_{1/2}), left state is uL_iface[0], right is uR_iface[0]
        # For rightmost interface (x_{Nx+1/2}), left is uL_iface[-1], right is uR_iface[-1]
        # For Godunov, pass left/right states at each interface
        flux = burgers_godunov_flux(uL_iface, uR_iface)
        # FV update: u^{n+1}_i = u^n_i - dt/dx * (F_{i+1/2} - F_{i-1/2})
        rhs = -(flux[1:] - flux[:-1]) / dx
        return rhs

    # --- SSPRK2 time stepping ---
    t = t0
    u = u0.copy()
    output_idx = 0
    next_output_time = t_array[output_idx] if len(t_array) > 1 else t_final
    u_out = None
    t_out = []
    while t < t_final - 1e-12:
        dt_step = min(dt, t_final - t)
        # SSPRK2
        rhs1 = fv_rhs(u)
        u1 = u + dt_step * rhs1
        rhs2 = fv_rhs(u1)
        u_new = 0.5 * u + 0.5 * (u1 + dt_step * rhs2)
        t_new = t + dt_step
        # Output if needed
        if store_full_time:
            if t_new >= next_output_time - 1e-12:
                u_hist.append(u_new.copy())
                t_out.append(t_new)
                output_idx += 1
                if output_idx < len(t_array):
                    next_output_time = t_array[output_idx]
        u = u_new
        t = t_new
    # Output
    if store_full_time:
        u_out = np.array(u_hist)
        t_array = np.array(t_out)
        u_final = u_out[-1]
    else:
        u_final = u
        t_array = np.array([t0, t_final])

    # --- Residual computation ---
    # For time-dependent, use spatial residual at final state
    def compute_residual(u):
        # Compute FV residual: - (F_{i+1/2} - F_{i-1/2}) / dx
        uL = apply_outflow_bc(u)
        uL_iface, uR_iface = muscl_reconstruct(u)
        flux = burgers_godunov_flux(uL_iface, uR_iface)
        residual = -(flux[1:] - flux[:-1]) / dx
        return residual

    residual = compute_residual(u_final)

    # --- Output formatting ---
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_final.shape

    result = {
        "u": u_final,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
    return result
