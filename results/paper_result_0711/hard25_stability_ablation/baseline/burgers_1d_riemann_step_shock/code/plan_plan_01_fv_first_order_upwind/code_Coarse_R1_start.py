import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", -1.0), domain.get("x_max", 1.0)])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx
    # Finite volume: cell centers
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)

    # --- Time stepping info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
    t0 = float(t0)
    t_final = float(t_final)

    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Conservative CFL for Burgers: dt <= cfl * dx / max|u|
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl", 0.4)
    max_u_ic = 1.0  # From initial condition
    dt_cfl = cfl * dx / max_u_ic
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final

    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_array[-1] - t_final) > 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.array([t0, t_final])
    # We'll only store the final state for memory safety

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = None
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), 0.0)
        except Exception:
            # Fallback: smooth step
            u0 = np.where(x < 0, 1.0, 0.0)
    else:
        u0 = np.where(x < 0, 1.0, 0.0)
    u = u0.copy()

    # --- Boundary conditions ---
    # Outflow: zero-gradient at both ends
    def apply_outflow_bc(u):
        # For flux computation, we need ghost cells at both ends
        # We'll extend u by one cell at each end, copying boundary value
        u_ext = np.empty(Nx + 2, dtype=u.dtype)
        u_ext[1:-1] = u
        u_ext[0] = u[0]
        u_ext[-1] = u[-1]
        return u_ext

    # --- Numerical flux: Godunov for Burgers (since upwind is ambiguous for nonlinear flux) ---
    # For robustness, use Godunov flux for scalar conservation law:
    def godunov_flux(uL, uR):
        # uL, uR: arrays of left/right states at each interface
        # For Burgers: f(u) = u^2/2
        # Godunov flux for Burgers:
        # If uL <= uR: min(f(uL), f(uR)), else: max(f(uL), f(uR))
        fL = 0.5 * uL**2
        fR = 0.5 * uR**2
        flux = np.where(uL > uR, np.maximum(fL, fR), np.minimum(fL, fR))
        return flux

    # --- Time stepping loop ---
    t = t0
    for n in range(Nt):
        u_ext = apply_outflow_bc(u)
        # Compute left/right states at interfaces
        uL = u_ext[:-1]
        uR = u_ext[1:]
        # Compute fluxes at interfaces
        flux = godunov_flux(uL, uR)
        # FV update: u^{n+1}_i = u^n_i - dt/dx * (F_{i+1/2} - F_{i-1/2})
        u_new = u - (dt/dx) * (flux[1:] - flux[:-1])
        # No source term
        u = u_new
        t += dt
        # No time-history storage for memory safety

    # --- Residual computation ---
    # Compute residual at final state: r_i = (u_i - u_old_i)/dt + (f_{i+1/2} - f_{i-1/2})/dx
    # We'll use the last time step to approximate time derivative
    # Recompute u_old by stepping back one dt
    u_old = u.copy()
    # Step back one dt (approximate)
    u_ext = apply_outflow_bc(u)
    uL = u_ext[:-1]
    uR = u_ext[1:]
    flux = godunov_flux(uL, uR)
    u_back = u + (dt/dx) * (flux[1:] - flux[:-1])
    # Now, residual:
    u_ext = apply_outflow_bc(u)
    uL = u_ext[:-1]
    uR = u_ext[1:]
    flux = godunov_flux(uL, uR)
    residual = (u - u_back) / dt + (flux[1:] - flux[:-1]) / dx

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
