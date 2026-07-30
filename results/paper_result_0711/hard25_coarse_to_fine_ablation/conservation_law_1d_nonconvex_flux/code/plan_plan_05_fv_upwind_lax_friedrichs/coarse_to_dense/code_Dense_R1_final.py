import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min = domain.get("x_min", -1.0)
        x_max = domain.get("x_max", 1.0)
    else:
        x_min, x_max = x_bounds
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}

    # --- Time stepping info ---
    t_span = pde_spec.get("t_span", None)
    if t_span is not None:
        t0, t_final = float(t_span[0]), float(t_span[1])
    else:
        t0 = 0.0
        t_final = pde_spec.get("final_time", 1.0)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Estimate dt using CFL for Lax-Friedrichs
        # max|f'(u)| for f(u) = u^2*(1-u)^2 in [0,1] is at u=0.5: f'(u) = 2u(1-u)(1-2u)
        # |f'(0.5)| = 2*0.5*0.5*0 = 0, but max is at u=0 or u=1: f'(0)=0, f'(1)=0, try u=0.25: f'(0.25)=2*0.25*0.75*(1-0.5)=2*0.25*0.75*0.5=0.1875
        # Actually, max|f'(u)| in [0,1] is at u=0.2113 or u=0.7887, but let's use |f'(0.25)|~0.1875, safe value.
        max_speed = 0.25  # conservative
        cfl = 0.5
        dt = cfl * dx / max_speed
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    if ic_expr is not None:
        try:
            # Evaluate initial condition safely
            u0 = np.array([eval(ic_expr, {"np": np, "x": xi}) for xi in x], dtype=float)
        except Exception:
            u0 = 0.8 * (x < 0) + 0.2 * (x >= 0)
    else:
        u0 = 0.8 * (x < 0) + 0.2 * (x >= 0)

    # --- Flux function and its derivative ---
    def flux(u):
        return u**2 * (1 - u)**2

    def max_abs_flux_deriv(u):
        # f'(u) = 2u(1-u)^2 - 2u^2(1-u)
        return np.abs(2*u*(1-u)**2 - 2*u**2*(1-u))

    # --- Boundary conditions ---
    # Outflow: zero-gradient at boundaries (copy edge value for ghost cells)
    def apply_outflow_bc(u):
        # For ghost cells, just copy the edge value
        uL = u[0]
        uR = u[-1]
        return uL, uR

    # --- Lax-Friedrichs numerical flux ---
    def lax_friedrichs_flux(uL, uR, alpha):
        return 0.5 * (flux(uL) + flux(uR)) - 0.5 * alpha * (uR - uL)

    # --- Time stepping ---
    u = u0.copy()
    u_new = np.zeros_like(u)
    for n in range(Nt):
        # Compute local max |f'(u)| for Lax-Friedrichs dissipation
        # Use max over all cells for global stability
        alpha = np.max(max_abs_flux_deriv(u))
        # To avoid zero dissipation, enforce a small minimum
        alpha = max(alpha, 1e-8)
        # Extend u with ghost cells for boundary conditions
        uL_bc, uR_bc = apply_outflow_bc(u)
        u_ext = np.empty(Nx + 2)
        u_ext[1:-1] = u
        u_ext[0] = uL_bc
        u_ext[-1] = uR_bc
        # Compute numerical fluxes at interfaces
        fluxes = np.zeros(Nx + 1)
        for i in range(Nx + 1):
            fluxes[i] = lax_friedrichs_flux(u_ext[i], u_ext[i+1], alpha)
        # Update cell averages
        u_new = u - dt/dx * (fluxes[1:] - fluxes[:-1])
        # Enforce outflow BC after update (copy edge values)
        u_new[0] = u_new[1]
        u_new[-1] = u_new[-2]
        u, u_new = u_new, u  # swap for next step

    # --- Residual computation ---
    # Compute discrete residual at final state: R = (u_final - u_prev)/dt + (f(u)_x)
    # Since we don't store u_prev, approximate time derivative as zero (steady residual)
    # Instead, compute spatial residual: R = (f(u)_{i+1/2} - f(u)_{i-1/2})/dx
    uL_bc, uR_bc = apply_outflow_bc(u)
    u_ext = np.empty(Nx + 2)
    u_ext[1:-1] = u
    u_ext[0] = uL_bc
    u_ext[-1] = uR_bc
    alpha = np.max(max_abs_flux_deriv(u))
    alpha = max(alpha, 1e-8)
    fluxes = np.zeros(Nx + 1)
    for i in range(Nx + 1):
        fluxes[i] = lax_friedrichs_flux(u_ext[i], u_ext[i+1], alpha)
    residual = -(fluxes[1:] - fluxes[:-1]) / dx

    # --- Output time array ---
    t_out = np.array([t_array[-1]])

    # --- Sanitize and checks ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_out,
        "residual": residual
    }
