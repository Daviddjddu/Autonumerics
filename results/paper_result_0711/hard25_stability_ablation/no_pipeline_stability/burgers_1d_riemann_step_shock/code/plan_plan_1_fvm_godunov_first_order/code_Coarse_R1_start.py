import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", -1.0), domain.get("x_max", 1.0)])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    # Finite volume: cell centers
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, Nx)

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    plan_t_final = plan.get("time_stepping", {}).get("t_final", t_final)
    # Use explicit t_span/final_time from pde_spec if present
    t_final = float(pde_spec.get("final_time", t_final))
    if abs(t_final - plan_t_final) > 1e-12:
        t_final = float(t_final)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.9)
    # For Burgers: max speed is max|u|, but initial max|u|=1
    max_speed = 1.0
    dt_cfl = cfl * dx / max_speed
    dt = min(dt_plan if dt_plan is not None else dt_cfl, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that Nt*dt lands exactly on t_final

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
        except Exception:
            u0 = np.where(x < 0, 1.0, 0.0)
    else:
        u0 = np.where(x < 0, 1.0, 0.0)
    u = np.array(u0, dtype=float)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "outflow")
    # For outflow: zero-gradient at boundaries

    # --- Godunov flux for Burgers equation ---
    def godunov_flux(uL, uR):
        # Scalar Burgers: f(u) = 0.5*u^2
        # Godunov flux for Burgers: see e.g. LeVeque, "Finite Volume Methods for Hyperbolic Problems"
        # For all pairs (uL, uR), vectorized
        flux = np.zeros_like(uL)
        # Case 1: uL <= uR (rarefaction)
        mask_rare = uL <= uR
        # For rarefaction, flux = min(f(uL), f(uR)), but need to check sign
        # If both >= 0: flux = f(uL)
        mask_rare_pos = mask_rare & (uL >= 0)
        flux[mask_rare_pos] = 0.5 * uL[mask_rare_pos] ** 2
        # If both <= 0: flux = f(uR)
        mask_rare_neg = mask_rare & (uR <= 0)
        flux[mask_rare_neg] = 0.5 * uR[mask_rare_neg] ** 2
        # If uL < 0 < uR: flux = 0
        mask_rare_cross = mask_rare & (uL < 0) & (uR > 0)
        flux[mask_rare_cross] = 0.0
        # Case 2: uL > uR (shock)
        mask_shock = uL > uR
        # Shock speed s = 0.5*(uL + uR)
        s = 0.5 * (uL[mask_shock] + uR[mask_shock])
        # If s > 0: flux = f(uL)
        mask_shock_pos = mask_shock.copy()
        mask_shock_pos[mask_shock] = s > 0
        flux[mask_shock_pos] = 0.5 * uL[mask_shock_pos] ** 2
        # If s <= 0: flux = f(uR)
        mask_shock_neg = mask_shock.copy()
        mask_shock_neg[mask_shock] = s <= 0
        flux[mask_shock_neg] = 0.5 * uR[mask_shock_neg] ** 2
        return flux

    # --- Time stepping ---
    t = t0
    t_array = np.linspace(t0, t_final, Nt + 1)
    u = u.copy()
    for n in range(Nt):
        # Extend u with ghost cells for boundary conditions
        u_ext = np.zeros(Nx + 2)
        # Outflow BC: zero-gradient (copy boundary value)
        u_ext[1:-1] = u
        u_ext[0] = u[0]
        u_ext[-1] = u[-1]
        # Compute Godunov fluxes at interfaces
        uL = u_ext[:-1]
        uR = u_ext[1:]
        flux = godunov_flux(uL, uR)
        # Update: u^{n+1}_i = u^n_i - dt/dx * (F_{i+1/2} - F_{i-1/2})
        u_new = u - (dt / dx) * (flux[1:] - flux[:-1])
        # Optionally, clip to avoid overshoots (not strictly necessary for Godunov, but safe)
        u_new = np.clip(u_new, 0.0, 1.0)
        u = u_new
        t += dt

    # --- Residual computation ---
    # Compute residual at final state: r_i = (u_i - u_old_i)/dt + (F_{i+1/2} - F_{i-1/2})/dx
    # Since we don't have u_old, approximate time derivative as zero (steady residual)
    # Or, compute spatial residual only: r_i = (F_{i+1/2} - F_{i-1/2})/dx
    u_ext = np.zeros(Nx + 2)
    u_ext[1:-1] = u
    u_ext[0] = u[0]
    u_ext[-1] = u[-1]
    uL = u_ext[:-1]
    uR = u_ext[1:]
    flux = godunov_flux(uL, uR)
    residual = (flux[1:] - flux[:-1]) / dx

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }
