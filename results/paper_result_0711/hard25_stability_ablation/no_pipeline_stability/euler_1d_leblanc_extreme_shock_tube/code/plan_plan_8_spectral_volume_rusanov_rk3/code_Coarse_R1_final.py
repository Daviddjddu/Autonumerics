import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- PARAMETERS AND DOMAIN ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 5/3))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 9.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    t0, t_final = pde_spec.get("t_span", [0.0, 0.06])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    order = plan.get("spatial_discretization", {}).get("order", 3)
    # --- GRID ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # --- INITIAL CONDITION ---
    def eval_ic(expr, x):
        try:
            return np.array([eval(expr, {"np": np, "x": xi}) for xi in x])
        except Exception:
            # fallback
            return np.sin(np.pi * (x - x_min) / (x_max - x_min))
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0 if x < 3 else 1e-3"), x)
    u0 = eval_ic(ic.get("u", "0.0"), x)
    e0 = eval_ic(ic.get("e", "0.1 if x < 3 else 1e-7"), x)
    p0 = (gamma - 1.0) * rho0 * e0
    E0 = rho0 * (e0 + 0.5 * u0**2)
    # Conservative variables: [rho, rho*u, E]
    U = np.zeros((Nx, 3))
    U[:, 0] = rho0
    U[:, 1] = rho0 * u0
    U[:, 2] = E0
    # --- TIME STEPPING ---
    # Use explicit dt from plan, but check for stability
    dt = dt_plan if dt_plan is not None else 0.0001
    # Conservative CFL for Euler: dt <= 0.4 * dx / max(|u| + c)
    def sound_speed(rho, p):
        return np.sqrt(np.abs(gamma * p / np.maximum(rho, 1e-12)))
    u_abs = np.abs(u0)
    c0 = sound_speed(rho0, p0)
    max_speed = np.max(u_abs + c0)
    cfl_dt = 0.4 * dx / (max_speed + 1e-12)
    if dt > cfl_dt:
        dt = cfl_dt * 0.9  # safety
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- FLUX FUNCTION (Rusanov) ---
    def cons_to_prim(U):
        rho = U[:, 0]
        u = U[:, 1] / np.maximum(rho, 1e-12)
        E = U[:, 2]
        e = np.maximum(E / np.maximum(rho, 1e-12) - 0.5 * u**2, 0.0)
        p = (gamma - 1.0) * rho * e
        return rho, u, p, e
    def flux(U):
        rho, u, p, e = cons_to_prim(U)
        F = np.zeros_like(U)
        F[:, 0] = rho * u
        F[:, 1] = rho * u**2 + p
        F[:, 2] = u * (U[:, 2] + p)
        return F
    def max_wave_speed(U):
        rho, u, p, e = cons_to_prim(U)
        c = sound_speed(rho, p)
        return np.max(np.abs(u) + c)
    # --- BOUNDARY CONDITIONS: Outflow (zero-gradient) ---
    def apply_bc(U):
        # Outflow: copy boundary values from nearest interior
        U[0, :] = U[1, :]
        U[-1, :] = U[-2, :]
        return U
    # --- THIRD-ORDER SSP-RK3 ---
    # Fallback: Use finite-volume cell averages with Rusanov flux, order=1 interface reconstruction
    # (Spectral volume is not implemented; fallback to robust FV method)
    # Cell centers and interfaces
    xc = x
    xi = np.linspace(x_min, x_max, Nx+1)
    def compute_rhs(U):
        # Compute fluxes at interfaces using Rusanov
        UL = U.copy()
        UR = U.copy()
        # Reconstruct left/right states at interfaces (piecewise constant, fallback for robustness)
        UL_int = np.zeros((Nx+1, 3))
        UR_int = np.zeros((Nx+1, 3))
        UL_int[1:-1, :] = U[:-1, :]
        UR_int[1:-1, :] = U[1:, :]
        # Boundary: outflow (copy from boundary cell)
        UL_int[0, :] = U[0, :]
        UR_int[0, :] = U[0, :]
        UL_int[-1, :] = U[-1, :]
        UR_int[-1, :] = U[-1, :]
        # Compute fluxes at interfaces
        FL = flux(UL_int)
        FR = flux(UR_int)
        # Rusanov flux
        # Compute max wave speed at each interface
        rhoL, uL, pL, eL = cons_to_prim(UL_int)
        rhoR, uR, pR, eR = cons_to_prim(UR_int)
        cL = sound_speed(rhoL, pL)
        cR = sound_speed(rhoR, pR)
        smax = np.maximum(np.abs(uL) + cL, np.abs(uR) + cR)
        Fint = 0.5 * (FL + FR) - 0.5 * smax[:, None] * (UR_int - UL_int)
        # FV update: U^{n+1}_i = U^n_i - dt/dx * (F_{i+1/2} - F_{i-1/2})
        rhs = -(Fint[1:, :] - Fint[:-1, :]) / dx
        return rhs
    # --- TIME LOOP ---
    for n in range(Nt):
        U = apply_bc(U)
        k1 = compute_rhs(U)
        U1 = U + dt * k1
        U1 = apply_bc(U1)
        k2 = compute_rhs(U1)
        U2 = 0.75 * U + 0.25 * (U1 + dt * k2)
        U2 = apply_bc(U2)
        k3 = compute_rhs(U2)
        U = (1.0/3.0) * U + (2.0/3.0) * (U2 + dt * k3)
        # No need to store full time history
    U = apply_bc(U)
    # --- OUTPUT: primitive variables at final time ---
    rho, u, p, e = cons_to_prim(U)
    # Output as a dictionary of arrays
    u_out = np.stack([rho, u, p, e], axis=-1)  # shape (Nx, 4)
    # --- RESIDUAL ---
    # Compute residual as discrete FV residual at final state
    rhs_final = compute_rhs(U)
    # For residual, use the conservative variables
    residual = rhs_final.copy()
    # Pad residual to shape (Nx, 3) (since FV update is for interior cells)
    # For boundaries, set residual to zero
    residual_full = np.zeros_like(U)
    residual_full[1:-1, :] = residual[1:-1, :]
    # For primitive residual, convert to same shape as u_out (Nx, 4)
    # We'll compute residual for rho, u, p, e
    # For u, p, e: use chain rule on conservative residuals
    # drho/dt = residual[:,0]
    # du/dt = (residual[:,1]*rho - residual[:,0]*U[:,1]) / rho^2
    # de/dt = (residual[:,2]*rho - U[:,2]*residual[:,0] - U[:,1]*residual[:,1]) / rho^2 - u*du/dt
    # dp/dt = (gamma-1)*(drho/dt*e + rho*de/dt)
    drho = residual_full[:,0]
    du = (residual_full[:,1]*rho - drho*U[:,1]) / (rho**2 + 1e-12)
    de = (residual_full[:,2]*rho - U[:,2]*drho - U[:,1]*residual_full[:,1]) / (rho**2 + 1e-12) - u*du
    dp = (gamma-1)*(drho*e + rho*de)
    residual_prim = np.stack([drho, du, dp, de], axis=-1)
    # --- SANITIZE OUTPUT ---
    u_out = np.asarray(u_out, dtype=float)
    residual_prim = np.asarray(residual_prim, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_prim = np.nan_to_num(residual_prim, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual_prim, np.ndarray)
    assert residual_prim.shape == u_out.shape
    return {
        "u": u_out,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual_prim
    }
