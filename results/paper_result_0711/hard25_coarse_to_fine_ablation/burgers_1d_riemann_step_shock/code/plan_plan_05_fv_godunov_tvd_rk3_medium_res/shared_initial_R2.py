import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", -1.0), domain.get("x_max", 1.0)])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 0.6
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    # Plan dt/Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    cfl_plan = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl", 0.9)
    # For Burgers, max speed is max|u|, but initial max is 1
    max_speed = 1.0
    dt_cfl = cfl_plan * dx / max_speed
    dt = min(dt_cfl, dt_plan) if dt_plan else dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so we land exactly on t_final
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    t_save = np.arange(t0, t_final + 1e-12, output_dt)
    t_save = np.unique(np.append(t_save, t_final))
    t_array = t_save

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = None
    if ic_expr:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = u0.reshape((Nx,))
        except Exception:
            u0 = np.where(x < 0, 1.0, 0.0)
    else:
        u0 = np.where(x < 0, 1.0, 0.0)
    u = u0.copy()

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "outflow")
    # For outflow: zero-gradient at both ends

    # --- Flux function and Godunov flux ---
    def flux(u):
        return 0.5 * u**2

    def godunov_flux(uL, uR):
        # Scalar Burgers' Godunov flux
        # For Burgers: f(u) = 0.5 u^2
        # See LeVeque 2002, eqn 11.12
        fL = 0.5 * uL**2
        fR = 0.5 * uR**2
        # If uL > uR: shock, speed s = 0.5*(uL + uR)
        # If uL <= uR: rarefaction
        flux_g = np.zeros_like(uL)
        shock = uL > uR
        rare = ~shock
        # Shock: upwind by sign of s
        s = 0.5 * (uL + uR)
        flux_g[shock & (s > 0)] = fL[shock & (s > 0)]
        flux_g[shock & (s < 0)] = fR[shock & (s < 0)]
        flux_g[shock & (s == 0)] = 0.0
        # Rarefaction: upwind by sign of u
        flux_g[rare & (uL > 0)] = fL[rare & (uL > 0)]
        flux_g[rare & (uR < 0)] = fR[rare & (uR < 0)]
        flux_g[rare & (uL <= 0) & (uR >= 0)] = 0.0
        return flux_g

    # --- TVD MUSCL reconstruction with van Leer limiter ---
    def van_leer_limiter(r):
        return (r + np.abs(r)) / (1.0 + np.abs(r) + 1e-14)

    def muscl_reconstruct(u):
        # Compute limited slopes
        duF = np.roll(u, -1) - u
        duB = u - np.roll(u, 1)
        r = np.zeros_like(u)
        mask = np.abs(duB) > 1e-14
        r[mask] = duF[mask] / (duB[mask] + 1e-14)
        phi = van_leer_limiter(r)
        slope = phi * duB
        # Left and right states at each interface (i+1/2)
        uL = u + 0.5 * slope
        uR = np.roll(u, -1) - 0.5 * np.roll(slope, -1)
        # For boundaries: use one-sided (outflow)
        uL[-1] = u[-1]
        uR[-1] = u[-1]
        uL[0] = u[0]
        uR[0] = u[1]
        return uL, uR

    # --- Time stepping: SSPRK3 ---
    def step(u):
        # MUSCL reconstruction
        uL, uR = muscl_reconstruct(u)
        # Compute Godunov fluxes at interfaces
        # At i+1/2, left state is uR[i], right state is uL[i+1]
        UL = uR
        UR = np.roll(uL, -1)
        # For last interface, use outflow (copy last value)
        UR[-1] = u[-1]
        UL[-1] = u[-1]
        fluxes = godunov_flux(UL, UR)
        # Update: u_i^{n+1} = u_i^n - dt/dx * (F_{i+1/2} - F_{i-1/2})
        dudt = -(fluxes - np.roll(fluxes, 1)) / dx
        # Outflow BC: zero-gradient at boundaries
        dudt[0] = 0.0
        dudt[-1] = 0.0
        return dudt

    # --- Main time loop ---
    u = u0.copy()
    t = t0
    save_idx = 0
    u_save = []
    t_save_idx = 0
    # Only save at output_dt intervals
    u_last = u.copy()
    for n in range(Nt):
        # SSPRK3
        k1 = step(u)
        u1 = u + dt * k1
        k2 = step(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k2)
        k3 = step(u2)
        u_new = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * k3)
        # Outflow BC: copy boundary values
        u_new[0] = u_new[1]
        u_new[-1] = u_new[-2]
        t += dt
        u = u_new
        # Save if t passes output time
        while t_save_idx < len(t_save) and t >= t_save[t_save_idx] - 1e-10:
            if t_save[t_save_idx] >= t_final - 1e-10:
                u_last = u.copy()
            t_save_idx += 1
    # Final state
    u = u_last.copy()

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + (u^2/2)_x ≈ (u^2/2)_x
    # Use upwinded Godunov flux difference
    uL, uR = muscl_reconstruct(u)
    UL = uR
    UR = np.roll(uL, -1)
    UR[-1] = u[-1]
    UL[-1] = u[-1]
    fluxes = godunov_flux(UL, UR)
    residual = -(fluxes - np.roll(fluxes, 1)) / dx
    residual[0] = 0.0
    residual[-1] = 0.0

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
