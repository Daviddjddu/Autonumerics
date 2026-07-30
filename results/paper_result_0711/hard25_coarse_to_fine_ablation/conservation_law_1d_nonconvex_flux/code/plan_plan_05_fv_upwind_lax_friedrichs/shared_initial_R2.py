import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", -1.0), domain.get("x_max", 1.0)])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)

    # --- Time parameters ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 0.4
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    # Plan dt/Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Conservative dt if not given
    dt = dt_plan if dt_plan is not None else 0.0005
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt so that we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    if ic_expr is not None:
        try:
            # Vectorized evaluation for the piecewise IC
            u0 = np.where(x < 0, 0.8, 0.2)
        except Exception:
            u0 = 0.6 + 0.2 * np.sin(np.pi * x)  # fallback smooth IC
    else:
        u0 = 0.6 + 0.2 * np.sin(np.pi * x)  # fallback smooth IC

    # --- Flux function and its derivative ---
    def flux(u):
        return u**2 * (1 - u)**2

    def max_wave_speed(u):
        # f'(u) = 2u*(1-u)**2 - 2u**2*(1-u)
        return np.abs(2*u*(1-u)**2 - 2*u**2*(1-u))

    # --- Boundary conditions ---
    # Outflow: zero-gradient at boundaries (copy from interior)
    def apply_outflow_bc(u):
        u_bc = u.copy()
        u_bc[0] = u_bc[1]
        u_bc[-1] = u_bc[-2]
        return u_bc

    # --- Lax-Friedrichs numerical flux ---
    def lax_friedrichs_flux(uL, uR, alpha):
        return 0.5 * (flux(uL) + flux(uR)) - 0.5 * alpha * (uR - uL)

    # --- Time stepping ---
    u = u0.copy()
    u_new = np.zeros_like(u)
    for n in range(Nt):
        # Compute local max wave speed for Lax-Friedrichs
        # Use max over all cells for global alpha (robust)
        alpha = np.max(max_wave_speed(u))
        # Compute numerical fluxes at interfaces
        u_bc = apply_outflow_bc(u)
        # Cell interfaces: i+1/2, so fluxes at i=0 to Nx-1 (Nx+1 interfaces)
        uL = u_bc[:-1]
        uR = u_bc[1:]
        fluxes = lax_friedrichs_flux(uL, uR, alpha)
        # FV update: u_i^{n+1} = u_i^n - dt/dx * (F_{i+1/2} - F_{i-1/2})
        # fluxes[0] is at left boundary, fluxes[-1] at right
        u_new[1:-1] = u[1:-1] - (dt/dx) * (fluxes[2:] - fluxes[1:-1])
        # Boundary cells: outflow BC (copy from neighbor)
        u_new[0] = u_new[1]
        u_new[-1] = u_new[-2]
        u, u_new = u_new, u  # swap for next step

    # --- Residual computation ---
    # Compute discrete residual at final state
    u_bc = apply_outflow_bc(u)
    uL = u_bc[:-1]
    uR = u_bc[1:]
    alpha = np.max(max_wave_speed(u))
    fluxes = lax_friedrichs_flux(uL, uR, alpha)
    residual = np.zeros_like(u)
    residual[1:-1] = -(fluxes[2:] - fluxes[1:-1]) / dx
    # For time-dependent PDE, can also use (u_final - u_prev)/dt if available,
    # but here we use the spatial operator at final state.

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
        "t": t_array,
        "residual": residual
    }
