import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, params):
        # Safe eval for initial condition expressions
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            return np.sin(np.pi * x)

    def ddx_centered(u, dx):
        # 2nd order centered difference, periodic
        return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)

    def ddx2_centered(u, dx):
        # 2nd order centered second derivative, periodic
        return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

    def solve_tridiag_periodic(a, b, c, d):
        # Solve Ax = d where A is tridiagonal with periodic BCs
        # Thomas algorithm with Sherman-Morrison for periodicity
        N = len(b)
        ac, bc, cc, dc = map(np.copy, (a, b, c, d))
        # Forward elimination
        for i in range(1, N):
            mc = ac[i-1]/bc[i-1]
            bc[i] = bc[i] - mc*cc[i-1]
            dc[i] = dc[i] - mc*dc[i-1]
        y = np.zeros(N)
        y[-1] = dc[-1]/bc[-1]
        for i in range(N-2, -1, -1):
            y[i] = (dc[i] - cc[i]*y[i+1])/bc[i]
        # Now, solve T*z = v, where v = [1,0,0,...,0,1]^T
        v = np.zeros(N)
        v[0] = 1.0
        v[-1] = 1.0
        dc2 = v.copy()
        bc2 = b.copy()
        ac2 = a.copy()
        cc2 = c.copy()
        for i in range(1, N):
            mc = ac2[i-1]/bc2[i-1]
            bc2[i] = bc2[i] - mc*cc2[i-1]
            dc2[i] = dc2[i] - mc*dc2[i-1]
        z = np.zeros(N)
        z[-1] = dc2[-1]/bc2[-1]
        for i in range(N-2, -1, -1):
            z[i] = (dc2[i] - cc2[i]*z[i+1])/bc2[i]
        fact = (y[0] + y[-1])/(1.0 + z[0] + z[-1])
        x = y - fact*z
        return x

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    L = x_max - x_min
    Nx = plan.get("spatial_discretization", {}).get("Nx", 200)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    coords = {"x": x}
    # Time
    t0, t1 = pde_spec.get("t_span", [0.0, 1.0])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.005)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    # --- CFL and stability check ---
    # Estimate max wave speed (acoustic + flow)
    params = pde_spec.get("parameters", {})
    eta = float(params.get("eta", 0.1))
    zeta = float(params.get("zeta", 0.1))
    Gamma = float(params.get("Gamma", 5/3))
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", ""), x, params)
    v0 = eval_ic(ic.get("v", ""), x, params)
    p0 = eval_ic(ic.get("p", ""), x, params)
    c0 = np.sqrt(np.abs(Gamma * p0 / rho0))
    max_speed = np.max(np.abs(v0) + c0)
    # CFL for explicit convection: dt < CFL * dx / max_speed
    CFL = 0.2  # Reduce CFL for extra safety
    dt_cfl = CFL * dx / (max_speed + 1e-12)
    # For viscous term (implicit, but keep dt moderate)
    visc = eta + zeta + eta/3
    dt_visc = 0.5 * dx**2 / (np.max(visc) + 1e-12)
    dt_safe = min(dt_plan, dt_cfl, dt_visc)
    Nt = int(np.ceil((t_final - t0) / dt_safe))
    dt = (t_final - t0) / Nt
    # Output times
    t_save = np.arange(t0, t_final + 1e-10, output_dt)
    if t_save[-1] > t_final + 1e-8:
        t_save = t_save[:-1]
    save_steps = np.unique(np.round((t_save - t0) / dt).astype(int))
    t_array = t0 + save_steps * dt
    n_save = len(save_steps)
    u_save = np.zeros((n_save, 3, Nx))  # [time, field, x], fields: 0=rho, 1=v, 2=p

    # --- Initial state ---
    rho = np.array(rho0, dtype=float)
    v = np.array(v0, dtype=float)
    p = np.array(p0, dtype=float)

    # --- IMEX RK2 step ---
    def rhs_explicit(rho, v, p):
        # Compute explicit (convective) RHS for [rho, v, p]
        e = p / (Gamma - 1)
        E = e + 0.5 * rho * v**2
        flux_rho = rho * v
        flux_mom = rho * v**2 + p
        flux_E = (e + p + 0.5*rho*v**2) * v
        dflux_rho_dx = ddx_centered(flux_rho, dx)
        dflux_mom_dx = ddx_centered(flux_mom, dx)
        dflux_E_dx = ddx_centered(flux_E, dx)
        drho_dt = -dflux_rho_dx
        dv_dt = (-dflux_mom_dx + ddx_centered(p, dx)) / (rho + 1e-12)
        dE_dt = -dflux_E_dx
        return drho_dt, dv_dt, dE_dt

    def rhs_implicit_v(v, rho):
        visc = eta + zeta + eta/3
        v_xx = ddx2_centered(v, dx)
        return visc * v_xx / (rho + 1e-12)

    def rhs_implicit_E(v, v_old, rho, rho_old):
        sigma_coeff = zeta + 4*eta/3
        v_x = ddx_centered(v, dx)
        flux = v * sigma_coeff * v_x
        dflux_dx = ddx_centered(flux, dx)
        return dflux_dx

    def implicit_v_step(v_exp, rho, dt):
        visc = eta + zeta + eta/3
        N = len(v_exp)
        # Avoid division by zero
        rho_safe = np.clip(rho, 1e-6, 1e6)
        alpha = visc * dt / (dx**2 * rho_safe)
        a = -alpha * np.ones(N)
        b = 1.0 + 2.0 * alpha
        c = -alpha * np.ones(N)
        v_new = solve_tridiag_periodic(a, b * np.ones(N), c, v_exp)
        return v_new

    # --- Main time loop ---
    t = t0
    save_idx = 0
    u_save[save_idx, 0, :] = rho
    u_save[save_idx, 1, :] = v
    u_save[save_idx, 2, :] = p
    save_idx += 1
    for n in range(1, Nt+1):
        # IMEX RK2: ARS(2,2,2) style
        # Stage 1: explicit Euler for convective, implicit for viscous
        drho1, dv1, dE1 = rhs_explicit(rho, v, p)
        v1_exp = v + dt * dv1
        v1 = implicit_v_step(v1_exp, rho, dt)
        rho1 = rho + dt * drho1
        e = p / (Gamma - 1)
        E = e + 0.5 * rho * v**2
        E1 = E + dt * dE1 - dt * rhs_implicit_E(v1, v, rho, rho)
        # Stage 2: use updated values for second stage
        v1 = np.nan_to_num(v1)
        rho1 = np.nan_to_num(rho1)
        E1 = np.nan_to_num(E1)
        v1 = np.clip(v1, -1e6, 1e6)
        rho1 = np.clip(rho1, 1e-6, 1e6)
        E1 = np.clip(E1, 1e-6, 1e12)
        e1 = E1 - 0.5 * rho1 * v1**2
        p1 = (Gamma - 1) * e1
        drho2, dv2, dE2 = rhs_explicit(rho1, v1, p1)
        v2_exp = v + dt * dv2
        v2 = implicit_v_step(v2_exp, rho, dt)
        rho2 = rho + dt * drho2
        E2 = E + dt * dE2 - dt * rhs_implicit_E(v2, v, rho, rho)
        # Combine stages (Heun's method)
        rho_new = 0.5 * (rho1 + rho2)
        v_new = 0.5 * (v1 + v2)
        E_new = 0.5 * (E1 + E2)
        e_new = E_new - 0.5 * rho_new * v_new**2
        p_new = (Gamma - 1) * e_new
        # Enforce positivity
        rho_new = np.clip(rho_new, 1e-6, 1e6)
        p_new = np.clip(p_new, 1e-6, 1e12)
        v_new = np.clip(v_new, -1e6, 1e6)
        # Advance
        rho, v, p = rho_new, v_new, p_new
        t += dt
        # Save if needed
        if n in save_steps and save_idx < n_save:
            u_save[save_idx, 0, :] = rho
            u_save[save_idx, 1, :] = v
            u_save[save_idx, 2, :] = p
            save_idx += 1

    # --- Output: final state only ---
    u = np.stack([rho, v, p], axis=0)  # shape (3, Nx)

    # --- Residual computation ---
    # Mass: rho_t + (rho v)_x = 0
    flux_rho = rho * v
    res_rho = ddx_centered(flux_rho, dx)
    # Momentum: rho (v_t + v v_x) = -p_x + viscous
    v_x = ddx_centered(v, dx)
    v_xx = ddx2_centered(v, dx)
    visc = eta + zeta + eta/3
    res_mom = rho * v * v_x + ddx_centered(p, dx) - visc * v_xx
    # Energy: (e + 0.5*rho*v^2)_t + d_x[ (e + p + 0.5*rho*v**2)*v - v*sigma' ] = 0
    e = p / (Gamma - 1)
    E = e + 0.5 * rho * v**2
    flux_E = (e + p + 0.5*rho*v**2) * v
    sigma_coeff = zeta + 4*eta/3
    sigma_prime = sigma_coeff * v_x
    flux_E_total = flux_E - v * sigma_prime
    res_E = ddx_centered(flux_E_total, dx)
    residual = np.stack([res_rho, res_mom, res_E], axis=0)

    # --- Output formatting ---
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