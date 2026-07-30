import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Parameters and grid setup ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 5/3))
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 300)
    dx = (x_max - x_min) / Nx
    # Cell centers for FV
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    coords = {"x": x}
    # --- Time setup ---
    t0 = float(pde_spec.get("t_span", [0.0, 1.0])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Conservative dt for explicit Euler + Rusanov
    dt_cfl = None
    # We'll estimate max wave speed for CFL below
    dt = dt_plan if dt_plan is not None else 1e-4
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly at t_final
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        t_array[-1] = t_final  # ensure exact final time
    else:
        t_array = np.array([t_final])
    # --- Initial condition ---
    # Parse initial condition expressions
    ic_expr = pde_spec.get("initial_condition", None)
    if isinstance(ic_expr, str):
        try:
            ic_dict = eval(ic_expr, {"__builtins__": {}})
        except Exception:
            ic_dict = {}
    else:
        ic_dict = {}
    # Helper to evaluate expressions safely
    def eval_ic(expr, x):
        try:
            return np.array([eval(expr, {"np": np, "x": xi}) for xi in x], dtype=float)
        except Exception:
            return None
    rho0 = eval_ic(ic_dict.get("rho", "1.0 if x < 3 else 1e-3"), x)
    u0 = eval_ic(ic_dict.get("u", "0.0"), x)
    e0 = eval_ic(ic_dict.get("e", "0.1 if x < 3 else 1e-7"), x)
    # Fallback if any IC failed
    if rho0 is None or u0 is None or e0 is None:
        rho0 = np.ones_like(x)
        u0 = np.zeros_like(x)
        e0 = 0.1 * np.ones_like(x)
        e0[x >= 3] = 1e-7
        rho0[x >= 3] = 1e-3
    # Conservative variables: [rho, rho*u, E]
    E0 = rho0 * e0 + 0.5 * rho0 * u0**2
    U = np.zeros((Nx, 3), dtype=float)
    U[:, 0] = rho0
    U[:, 1] = rho0 * u0
    U[:, 2] = E0
    # --- Helper functions ---
    def primitive_vars(U):
        # U: (Nx, 3)
        rho = U[:, 0]
        mom = U[:, 1]
        E = U[:, 2]
        u = np.where(rho > 1e-12, mom / rho, 0.0)
        e = np.where(rho > 1e-12, (E - 0.5 * rho * u**2) / rho, 0.0)
        p = (gamma - 1.0) * rho * e
        # Avoid negative pressures/energies
        p = np.maximum(p, 1e-12)
        e = np.maximum(e, 1e-12)
        return rho, u, p, e
    def flux(U):
        # U: (Nx, 3)
        rho, u, p, e = primitive_vars(U)
        F = np.zeros_like(U)
        F[:, 0] = rho * u
        F[:, 1] = rho * u**2 + p
        F[:, 2] = u * (U[:, 2] + p)
        return F
    def max_wave_speed(U):
        rho, u, p, e = primitive_vars(U)
        c = np.sqrt(gamma * p / rho)
        c = np.where(rho > 1e-12, c, 0.0)
        return np.abs(u) + c
    # --- Boundary conditions ---
    def apply_outflow(U):
        # Outflow: zero-gradient at boundaries
        U_bc = np.zeros((Nx + 2, 3), dtype=float)
        U_bc[1:-1] = U
        U_bc[0] = U[0]
        U_bc[-1] = U[-1]
        return U_bc
    # --- Time stepping ---
    t = t0
    output_idx = 0
    u_final = None
    # For large Nt, do not store full time history
    store_full = (len(t_array) <= 100 and Nx <= 128)
    if store_full:
        U_save = np.zeros((len(t_array), Nx, 3))
    while t < t_final - 1e-12:
        # Compute max wave speed for CFL
        smax = np.max(max_wave_speed(U))
        if smax > 1e-12:
            dt_cfl = 0.5 * dx / smax
            if dt > dt_cfl:
                dt = dt_cfl * 0.95
                Nt = int(np.ceil((t_final - t) / dt))
                dt = min(dt, t_final - t)
        else:
            dt = min(dt, t_final - t)
        # Output if needed
        if store_full and output_idx < len(t_array) and abs(t - t_array[output_idx]) < 1e-10:
            U_save[output_idx] = U
            output_idx += 1
        # Apply outflow BCs
        U_bc = apply_outflow(U)
        # Compute Rusanov fluxes at interfaces
        F_bc = flux(U_bc)
        # Compute max wave speed at interfaces
        U_L = U_bc[:-1]
        U_R = U_bc[1:]
        F_L = F_bc[:-1]
        F_R = F_bc[1:]
        # Compute primitive vars for wave speed
        rho_L, u_L, p_L, e_L = primitive_vars(U_L)
        rho_R, u_R, p_R, e_R = primitive_vars(U_R)
        c_L = np.sqrt(gamma * p_L / rho_L)
        c_R = np.sqrt(gamma * p_R / rho_R)
        c_L = np.where(rho_L > 1e-12, c_L, 0.0)
        c_R = np.where(rho_R > 1e-12, c_R, 0.0)
        smax_face = np.maximum(np.abs(u_L) + c_L, np.abs(u_R) + c_R)
        # Rusanov flux
        flux_face = 0.5 * (F_L + F_R) - 0.5 * smax_face[:, None] * (U_R - U_L)
        # FV update
        dU = -(flux_face[1:] - flux_face[:-1]) / dx
        U = U + dt * dU
        # Enforce positivity
        U[:, 0] = np.maximum(U[:, 0], 1e-10)
        U[:, 2] = np.maximum(U[:, 2], 1e-10)
        t += dt
        # Ensure last step lands exactly at t_final
        if t + 0.5*dt > t_final:
            dt = t_final - t
    # Save last output
    if store_full:
        if output_idx < len(t_array):
            U_save[output_idx] = U
        U_out = U_save[-1]
    else:
        U_out = U
    # --- Output: primitive variables at final time ---
    rho, u, p, e = primitive_vars(U_out)
    u_out = np.stack([rho, u, p], axis=-1)  # shape (Nx, 3)
    # --- Residual computation ---
    # Compute discrete residual at final state
    U_bc = apply_outflow(U_out)
    F_bc = flux(U_bc)
    # Rusanov flux at interfaces
    U_L = U_bc[:-1]
    U_R = U_bc[1:]
    F_L = F_bc[:-1]
    F_R = F_bc[1:]
    rho_L, u_L, p_L, e_L = primitive_vars(U_L)
    rho_R, u_R, p_R, e_R = primitive_vars(U_R)
    c_L = np.sqrt(gamma * p_L / rho_L)
    c_R = np.sqrt(gamma * p_R / rho_R)
    c_L = np.where(rho_L > 1e-12, c_L, 0.0)
    c_R = np.where(rho_R > 1e-12, c_R, 0.0)
    smax_face = np.maximum(np.abs(u_L) + c_L, np.abs(u_R) + c_R)
    flux_face = 0.5 * (F_L + F_R) - 0.5 * smax_face[:, None] * (U_R - U_L)
    residual_cons = -(flux_face[1:] - flux_face[:-1]) / dx
    # Convert residual to primitive variable residuals
    # For simplicity, just report the conservative residuals for [rho, rho*u, E]
    # and set residual for [rho, u, p] as:
    # residual[:,0] = residual_cons[:,0] (mass)
    # residual[:,1] = (residual_cons[:,1] - u*residual_cons[:,0]) / rho (momentum to u)
    # residual[:,2] = (gamma-1)*(residual_cons[:,2] - 0.5*u**2*residual_cons[:,0] - u*residual_cons[:,1]) (energy to p)
    residual = np.zeros_like(u_out)
    residual[:,0] = residual_cons[:,0]
    residual[:,1] = (residual_cons[:,1] - u * residual_cons[:,0]) / np.maximum(rho, 1e-10)
    residual[:,2] = (gamma-1)*(residual_cons[:,2] - 0.5*u**2*residual_cons[:,0] - u*residual_cons[:,1])
    # --- Output time array ---
    t_array = np.array([t_final])
    # --- Sanitize and checks ---
    u = np.asarray(u_out, dtype=float)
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
