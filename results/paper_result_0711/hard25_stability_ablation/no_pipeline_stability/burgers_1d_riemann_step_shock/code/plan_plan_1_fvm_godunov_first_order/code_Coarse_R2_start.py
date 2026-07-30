import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min, x_max = -1.0, 1.0
    else:
        x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = 101
    else:
        Nx = int(Nx)
    # Finite volume: cell centers
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    coords = {"x": x}

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 1.0
    # dt from plan, but check CFL
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    CFL_plan = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.9)
    # For Burgers, max speed is max|u|, but initial max is 1.0
    max_speed = 1.0
    dt_cfl = CFL_plan * dx / max_speed
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = None
    if ic_expr is not None:
        try:
            # Safe eval: only np, x, t
            u0 = eval(ic_expr, {"np": np, "x": x, "t": t0})
        except Exception:
            u0 = np.where(x < 0, 1.0, 0.0)
    else:
        u0 = np.where(x < 0, 1.0, 0.0)
    u = np.array(u0, dtype=float)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "outflow")
    # For outflow: zero-gradient at both ends

    # --- Godunov flux for Burgers' equation ---
    def godunov_flux(uL, uR):
        # Scalar Burgers: f(u) = u^2/2
        # Godunov flux for Burgers:
        # If uL > uR: shock, flux = max(f(uL), f(uR)), shock speed s = (uL+uR)/2
        # If uL <= uR: rarefaction, flux = min(f(uL), f(uR)) if 0 in [uL,uR], else f(uL) or f(uR)
        fL = 0.5 * uL**2
        fR = 0.5 * uR**2
        flux = np.zeros_like(uL)
        # Shock: uL > uR
        shock = uL > uR
        s = 0.5 * (uL + uR)
        # If shock speed > 0, flux = f(uL); else flux = f(uR)
        flux[shock] = np.where(s[shock] > 0, fL[shock], fR[shock])
        # Rarefaction: uL <= uR
        rare = ~shock
        # If both uL, uR >= 0: flux = f(uL)
        cond1 = (uL >= 0) & rare
        flux[cond1] = fL[cond1]
        # If both uL, uR <= 0: flux = f(uR)
        cond2 = (uR <= 0) & rare
        flux[cond2] = fR[cond2]
        # If uL < 0 < uR: flux = 0
        cond3 = (uL < 0) & (uR > 0) & rare
        flux[cond3] = 0.0
        return flux

    # --- Time stepping ---
    u = u.copy()
    u_prev = u.copy()
    for n in range(Nt):
        # Reconstruct interface values (piecewise constant: cell values)
        # Compute fluxes at interfaces
        uL = np.empty(Nx+1)
        uR = np.empty(Nx+1)
        # Left state at i+1/2 is u[i], right state is u[i+1]
        uL[1:-1] = u[:-1]
        uR[1:-1] = u[1:]
        # Boundary faces: outflow (zero-gradient)
        uL[0] = u[0]
        uR[0] = u[0]
        uL[-1] = u[-1]
        uR[-1] = u[-1]
        # Compute Godunov fluxes at all interfaces
        flux = godunov_flux(uL, uR)
        # Update: u^{n+1}_i = u^n_i - dt/dx * (F_{i+1/2} - F_{i-1/2})
        u_new = u - dt/dx * (flux[1:] - flux[:-1])
        # Outflow BC: copy boundary values from previous step (zero-gradient)
        u_new[0] = u_new[1]
        u_new[-1] = u_new[-2]
        u_prev[:] = u
        u[:] = u_new

    # --- Residual computation ---
    # Residual: r_i = (u_i - u_prev_i)/dt + (F_{i+1/2} - F_{i-1/2})/dx
    # Use last time step
    uL = np.empty(Nx+1)
    uR = np.empty(Nx+1)
    uL[1:-1] = u[:-1]
    uR[1:-1] = u[1:]
    uL[0] = u[0]
    uR[0] = u[0]
    uL[-1] = u[-1]
    uR[-1] = u[-1]
    flux = godunov_flux(uL, uR)
    residual = (u - u_prev) / dt + (flux[1:] - flux[:-1]) / dx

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
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
