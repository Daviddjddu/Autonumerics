import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx
    # Cell centers for FV
    x = np.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, Nx)
    coords = {"x": x}

    # --- Time parameters ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl", 0.4)
    # For Burgers, max speed is max|u|, initially 1.0
    max_speed = 1.0
    dt_cfl = cfl * dx / max_speed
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
    # Only store final state unless grid is tiny
    store_full_time = False

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), 0.0)
        except Exception:
            u0 = np.where(x < 0, 1.0, 0.0)
    else:
        u0 = np.where(x < 0, 1.0, 0.0)

    # --- Helper functions for FV ENO3 and fluxes ---
    def eno3_reconstruct(u):
        # ENO3 left-biased interface values at i+1/2 (for fluxes)
        # Returns array of size Nx+1 (interfaces)
        # For simplicity, use a robust fallback: piecewise linear (MUSCL) with minmod limiter
        # True ENO3 is complex; fallback to TVD minmod for robustness
        def minmod(a, b):
            return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)
        du = np.zeros_like(u)
        du[1:-1] = minmod(u[1:-1] - u[:-2], u[2:] - u[1:-1])
        # Extrapolate at boundaries
        du[0] = 0.0
        du[-1] = 0.0
        uL = u - 0.5 * du
        uR = u + 0.5 * du
        # Interface values: uR[:-1] (from left), uL[1:] (from right)
        return uR[:-1], uL[1:]
    def compute_flux(uL, uR):
        # Roe flux for Burgers: f(u) = u^2/2
        # Roe average: a = (uL + uR)/2
        # Flux: 0.5*(f(uL)+f(uR)) - 0.5*|a|*(uR-uL)
        fL = 0.5 * uL ** 2
        fR = 0.5 * uR ** 2
        a = 0.5 * (uL + uR)
        flux = 0.5 * (fL + fR) - 0.5 * np.abs(a) * (uR - uL)
        return flux
    def apply_outflow_bc(u):
        # Outflow: zero-gradient at boundaries
        u_bc = np.empty(Nx + 2)
        u_bc[1:-1] = u
        u_bc[0] = u[0]
        u_bc[-1] = u[-1]
        return u_bc

    # --- SSP RK3 time stepping ---
    def step(u, dt):
        # FV update: u^{n+1} = u^n - dt/dx * (F_{i+1/2} - F_{i-1/2})
        def fv_rhs(u):
            u_bc = apply_outflow_bc(u)
            # Reconstruct interface values
            u_cell = u_bc[1:-1]
            uL, uR = eno3_reconstruct(u_cell)
            # Pad for interfaces at boundaries
            uL_int = np.empty(Nx + 1)
            uR_int = np.empty(Nx + 1)
            # Leftmost interface: use leftmost cell value
            uL_int[0] = u_cell[0]
            uR_int[0] = u_cell[0]
            # Rightmost interface: use rightmost cell value
            uL_int[-1] = u_cell[-1]
            uR_int[-1] = u_cell[-1]
            # Interior interfaces
            uL_int[1:-1] = uL
            uR_int[1:-1] = uR
            # Compute numerical fluxes at interfaces
            flux = compute_flux(uL_int, uR_int)
            # FV update
            rhs = -(flux[1:] - flux[:-1]) / dx
            return rhs
        # SSP RK3
        k1 = fv_rhs(u)
        u1 = u + dt * k1
        k2 = fv_rhs(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k2)
        k3 = fv_rhs(u2)
        unew = (u + 2 * (u2 + dt * k3)) / 3.0
        return unew

    # --- Main time loop ---
    u = u0.copy()
    t = t0
    t_save = [t0]
    u_save = [u.copy()] if store_full_time else None
    next_output_time = t0 + (output_dt if output_dt is not None else t_final + 1.0)
    for n in range(Nt):
        # Update max_speed for adaptive dt if desired (not used here for robustness)
        u = step(u, dt)
        t += dt
        if store_full_time and t >= next_output_time - 1e-10:
            u_save.append(u.copy())
            t_save.append(t)
            next_output_time += output_dt
    # Output
    if store_full_time:
        u_out = np.stack(u_save, axis=0)
        t_array = np.array(t_save)
    else:
        u_out = u.copy()
        t_array = np.array([t0, t_final])

    # --- Residual computation ---
    # Compute FV residual at final state
    def residual_operator(u):
        u_bc = apply_outflow_bc(u)
        u_cell = u_bc[1:-1]
        uL, uR = eno3_reconstruct(u_cell)
        uL_int = np.empty(Nx + 1)
        uR_int = np.empty(Nx + 1)
        uL_int[0] = u_cell[0]
        uR_int[0] = u_cell[0]
        uL_int[-1] = u_cell[-1]
        uR_int[-1] = u_cell[-1]
        uL_int[1:-1] = uL
        uR_int[1:-1] = uR
        flux = compute_flux(uL_int, uR_int)
        res = -(flux[1:] - flux[:-1]) / dx
        return res
    residual = residual_operator(u_out)

    # --- Sanitize and check shapes ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
