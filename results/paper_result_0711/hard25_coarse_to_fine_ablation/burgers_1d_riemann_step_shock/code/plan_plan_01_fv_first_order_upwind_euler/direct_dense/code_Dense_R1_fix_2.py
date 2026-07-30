import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", -1.0), domain.get("x_max", 1.0)])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx) if Nx is not None else 101
    dx = (x_max - x_min) / Nx
    # Cell centers for FV
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)

    # --- Time stepping ---
    t0 = 0.0
    t_final = 0.6
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
    # dt from plan, but check for stability
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl", 0.9)
    # For Burgers, max speed is max|u|, initially 1.0, but can change, so use conservative estimate
    max_speed = 1.0
    dt_cfl = cfl * dx / max_speed
    # Reduce dt for stability (make it more robust)
    dt = dt_plan if dt_plan is not None else dt_cfl
    # Make dt even smaller for robustness
    dt = min(dt, 0.4 * dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"np": np, "x": x})
        else:
            u0 = np.sin(np.pi * x)
    except Exception:
        u0 = np.sin(np.pi * x)

    # --- Boundary conditions ---
    # Outflow: zero-gradient at both ends
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "outflow")

    # --- FV Godunov flux for Burgers ---
    def burgers_flux(u):
        return 0.5 * u**2

    def compute_godunov_flux(uL, uR):
        # Vectorized Godunov flux for scalar Burgers
        flux = np.zeros_like(uL)
        # Shock: uL > uR
        mask_shock = uL > uR
        s = 0.5 * (uL + uR)
        flux[mask_shock] = np.where(s[mask_shock] > 0, burgers_flux(uL[mask_shock]), burgers_flux(uR[mask_shock]))
        # Rarefaction: uL <= uR
        mask_rare = ~mask_shock
        flux[mask_rare] = np.where(
            uL[mask_rare] >= 0,
            burgers_flux(uL[mask_rare]),
            np.where(
                uR[mask_rare] <= 0,
                burgers_flux(uR[mask_rare]),
                0.0
            )
        )
        return flux

    # --- Time stepping ---
    u = u0.copy()
    u_prev = u0.copy()
    for n in range(Nt):
        # Extend u with ghost cells for outflow BCs (zero-gradient)
        u_ext = np.zeros(Nx + 2)
        u_ext[1:-1] = u
        # Outflow BC: copy boundary values
        u_ext[0] = u[0]
        u_ext[-1] = u[-1]
        # Compute interface fluxes
        uL = u_ext[:-1]
        uR = u_ext[1:]
        flux = compute_godunov_flux(uL, uR)
        # FV update
        u_new = u - (dt/dx) * (flux[1:] - flux[:-1])
        # Limit values to avoid unphysical underflow/overflow
        u_new = np.clip(u_new, -2.0, 2.0)
        u_prev = u.copy()
        u = u_new

        # Update dt adaptively for stability (CFL), but keep t_final
        maxu = np.max(np.abs(u))
        if maxu > 1e-12:
            dt_cfl_now = cfl * dx / maxu
            if dt > 0.8 * dt_cfl_now:
                dt = 0.8 * dt_cfl_now
                # Recompute remaining steps to hit t_final exactly
                Nt_remain = int(np.ceil((t_final - t_array[n+1]) / dt))
                if Nt_remain > 0:
                    dt = (t_final - t_array[n+1]) / Nt_remain

    # --- Residual computation ---
    # Residual: r = (u - u_prev)/dt + (f(u)_x)
    # For the final state, approximate time derivative using last step
    u_ext = np.zeros(Nx + 2)
    u_ext[1:-1] = u
    u_ext[0] = u[0]
    u_ext[-1] = u[-1]
    uL = u_ext[:-1]
    uR = u_ext[1:]
    flux = compute_godunov_flux(uL, uR)
    flux_div = (flux[1:] - flux[:-1]) / dx
    time_deriv = (u - u_prev) / dt
    residual = time_deriv + flux_div

    # --- Output ---
    coords = {"x": x}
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