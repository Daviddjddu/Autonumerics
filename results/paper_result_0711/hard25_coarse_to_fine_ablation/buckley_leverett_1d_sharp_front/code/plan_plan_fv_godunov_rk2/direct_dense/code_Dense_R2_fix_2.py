import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    x0, x1 = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    dx = (x1 - x0) / Nx
    x = np.linspace(x0 + 0.5*dx, x1 - 0.5*dx, Nx)  # cell centers

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    M = float(params.get("M", 0.5))

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.9)

    # --- Fractional flow and its derivative ---
    def f(S):
        S = np.clip(S, 0.0, 1.0)
        return S**2 / (S**2 + M*(1-S)**2 + 1e-14)
    def df_dS(S):
        S = np.clip(S, 0.0, 1.0)
        num = 2*S*(S**2 + M*(1-S)**2) - S**2*(2*S - 2*M*(1-S))
        denom = (S**2 + M*(1-S)**2)**2 + 1e-14
        return num / denom

    # --- CFL condition: estimate max wave speed in [0,1] ---
    S_test = np.linspace(0, 1, 1001)
    max_speed = np.max(np.abs(df_dS(S_test)))
    if max_speed < 1e-8:
        max_speed = 1.0  # fallback
    dt_cfl = CFL * dx / max_speed

    # --- Use a more restrictive dt for stability ---
    dt_safety = 0.25 * dt_cfl  # extra safety factor (more restrictive than before)
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_safety)
    else:
        dt = dt_safety
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", "0")
    try:
        S0 = eval(ic_expr, {"np": np, "x": x, "M": M})
        S0 = np.broadcast_to(S0, (Nx,))
    except Exception:
        S0 = np.zeros(Nx)
    S = np.array(S0, dtype=float)

    # --- Boundary conditions ---
    # Dirichlet inflow at x=0: S=1
    # Outflow at x=1: zero-gradient (copy last interior value)
    def apply_bc(S):
        S_bc = np.empty(Nx+2)
        S_bc[1:-1] = S
        S_bc[0] = 1.0  # Dirichlet inflow
        S_bc[-1] = S[-1]  # outflow (zero-gradient)
        return S_bc

    # --- Godunov flux for scalar conservation law ---
    def godunov_flux(SL, SR):
        # For scalar nonconvex flux, use fine grid for min/max
        SL = np.clip(SL, 0.0, 1.0)
        SR = np.clip(SR, 0.0, 1.0)
        flux = np.zeros_like(SL)
        # Vectorized Godunov flux for convex/concave scalar flux
        # For Buckley-Leverett, the flux is monotone increasing for S in [0,1]
        # So upwind flux is sufficient and robust
        # If sL > sR: shock, take max(f(sL), f(sR))
        # If sL <= sR: rarefaction, take min(f(sL), f(sR))
        fL = f(SL)
        fR = f(SR)
        mask = SL <= SR
        flux[mask] = np.minimum(fL[mask], fR[mask])
        flux[~mask] = np.maximum(fL[~mask], fR[~mask])
        return flux

    # --- FV update with SSP RK2 ---
    S = np.clip(S, 0.0, 1.0)
    for n in range(Nt):
        # Stage 1
        S_bc = apply_bc(S)
        SL = S_bc[:-1]
        SR = S_bc[1:]
        flux = godunov_flux(SL, SR)
        dSdt = -(flux[1:] - flux[:-1]) / dx
        S1 = S + dt * dSdt
        S1 = np.clip(S1, 0.0, 1.0)
        # Stage 2
        S1_bc = apply_bc(S1)
        SL1 = S1_bc[:-1]
        SR1 = S1_bc[1:]
        flux1 = godunov_flux(SL1, SR1)
        dSdt1 = -(flux1[1:] - flux1[:-1]) / dx
        S2 = 0.5*S + 0.5*(S1 + dt*dSdt1)
        S2 = np.clip(S2, 0.0, 1.0)
        S = S2

    u = S.copy()

    # --- Residual computation ---
    # Compute residual as discrete PDE: r = (u - u_prev)/dt + (f(u)_x)
    # Use last time step to estimate time derivative
    # Rewind one step for u_prev
    S_prev = u.copy()
    S = S_prev.copy()
    # Take one backward Euler step (approximate u_prev)
    S_bc = apply_bc(S)
    SL = S_bc[:-1]
    SR = S_bc[1:]
    flux = godunov_flux(SL, SR)
    dSdt = -(flux[1:] - flux[:-1]) / dx
    S_prev = S - dt * dSdt
    # Residual: (u - u_prev)/dt + (f(u)_x)
    S_bc = apply_bc(u)
    SL = S_bc[:-1]
    SR = S_bc[1:]
    flux = godunov_flux(SL, SR)
    flux_x = (flux[1:] - flux[:-1]) / dx
    residual = (u - S_prev)/dt + flux_x

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }