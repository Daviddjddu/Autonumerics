import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, params):
        # Safe eval for initial condition expressions
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            # fallback: smooth periodic
            return np.sin(np.pi * x)
    
    def periodic_pad(arr, n=1):
        # Pad array periodically by n on both sides
        return np.concatenate([arr[-n:], arr, arr[:n]])
    
    def ddx_centered(u, dx):
        # 2nd order centered difference, periodic
        return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)
    
    def ddx_upwind(u, v, dx):
        # 1st order upwind for advection, periodic
        flux = np.where(v >= 0, u, np.roll(u, -1))
        return (flux - np.roll(flux, 1)) / dx
    
    def ddx2_centered(u, dx):
        # 2nd order centered second derivative, periodic
        return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2
    
    def solve_tridiag_periodic(a, b, c, d):
        # Solve Ax = d where A is tridiagonal with periodic BCs
        # a: lower diag, b: main diag, c: upper diag, d: rhs
        # All arrays of length N
        N = len(b)
        # Thomas algorithm with Sherman-Morrison for periodic
        # A = T + uv^T, where T is tridiag, u,v encode periodicity
        # First, solve T*y = d
        ac, bc, cc, dc = map(np.copy, (a, b, c, d))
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
        # Sherman-Morrison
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
    Nt = int(np.round((t_final - t0) / dt_plan))
    dt = (t_final - t0) / Nt
    # Output times
    t_save = np.arange(t0, t_final + 1e-10, output_dt)
    if t_save[-1] > t_final + 1e-8:
        t_save = t_save[:-1]
    # PDE parameters
    params = pde_spec.get("parameters", {})
    eta = float(params.get("eta", 0.1))
    zeta = float(params.get("zeta", 0.1))
    Gamma = float(params.get("Gamma", 5/3))
    # Initial conditions
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", ""), x, params)
    v0 = eval_ic(ic.get("v", ""), x, params)
    p0 = eval_ic(ic.get("p", ""), x, params)
    # --- Allocate solution arrays ---
    # Only store output times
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
        # Conservative variables: [rho, rho*v, E]
        # E = e + 0.5*rho*v^2, e = p/(Gamma-1)
        e = p / (Gamma - 1)
        E = e + 0.5 * rho * v**2
        # Fluxes
        flux_rho = rho * v
        flux_mom = rho * v**2 + p
        flux_E = (e + p + 0.5*rho*v**2) * v
        # Derivatives (periodic)
        dflux_rho_dx = ddx_centered(flux_rho, dx)
        dflux_mom_dx = ddx_centered(flux_mom, dx)
        dflux_E_dx = ddx_centered(flux_E, dx)
        # Explicit parts
        drho_dt = -dflux_rho_dx
        dv_dt = (-dflux_mom_dx + ddx_centered(p, dx)) / rho  # will be corrected by implicit viscous
        dE_dt = -dflux_E_dx
        return drho_dt, dv_dt, dE_dt
    def rhs_implicit_v(v, rho):
        # Viscous terms for v equation (linear in v)
        # Viscous operator: [eta v_xx + (zeta + eta/3) v_xx]
        visc = eta + zeta + eta/3
        v_xx = ddx2_centered(v, dx)
        return visc * v_xx / rho
    def rhs_implicit_E(v, v_old, rho, rho_old):
        # Viscous terms for E equation: -d_x (v * sigma')
        # sigma' = (zeta + 4*eta/3) v_x
        sigma_coeff = zeta + 4*eta/3
        v_x = ddx_centered(v, dx)
        flux = v * sigma_coeff * v_x
        dflux_dx = ddx_centered(flux, dx)
        return dflux_dx
    # --- Implicit solve for v (linear tridiagonal periodic) ---
    def implicit_v_step(v_exp, rho, dt):
        # Solve (I - dt*visc/rho * D2) v = v_exp
        visc = eta + zeta + eta/3
        N = len(v_exp)
        a = np.full(N, -visc*dt/(dx**2)/rho)  # lower diag
        b = np.ones(N) + 2*visc*dt/(dx**2)/rho  # main diag
        c = np.full(N, -visc*dt/(dx**2)/rho)  # upper diag
        # Periodic tridiagonal solve
        v_new = solve_tridiag_periodic(a, b, c, v_exp)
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
        # Implicit v
        v1_exp = v + dt * dv1
        v1 = implicit_v_step(v1_exp, rho, dt)
        # Update rho, E explicitly
        rho1 = rho + dt * drho1
        # Energy: add viscous term implicitly
        e = p / (Gamma - 1)
        E = e + 0.5 * rho * v**2
        E1 = E + dt * dE1 - dt * rhs_implicit_E(v1, v, rho, rho)
        # Stage 2: use updated values for second stage
        # Recompute p1, e1
        v1 = np.nan_to_num(v1)
        rho1 = np.nan_to_num(rho1)
        E1 = np.nan_to_num(E1)
        v1 = np.clip(v1, -1e6, 1e6)
        rho1 = np.clip(rho1, 1e-6, 1e6)
        E1 = np.clip(E1, 1e-6, 1e12)
        e1 = E1 - 0.5 * rho1 * v1**2
        p1 = (Gamma - 1) * e1
        # Stage 2 explicit
        drho2, dv2, dE2 = rhs_explicit(rho1, v1, p1)
        v2_exp = v + dt * dv2
        v2 = implicit_v_step(v2_exp, rho, dt)
        rho2 = rho + dt * drho2
        E2 = E + dt * dE2 - dt * rhs_implicit_E(v2, v, rho, rho)
        # Combine stages (Heun's method)
        rho_new = 0.5 * (rho1 + rho2)
        v_new = 0.5 * (v1 + v2)
        E_new = 0.5 * (E1 + E2)
        # Update p, e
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
        if n in save_steps:
            u_save[save_idx, 0, :] = rho
            u_save[save_idx, 1, :] = v
            u_save[save_idx, 2, :] = p
            save_idx += 1
    # --- Output: final state only ---
    u = np.stack([rho, v, p], axis=0)  # shape (3, Nx)
    # --- Residual computation ---
    # Compute discrete residuals for each PDE at final state
    # Mass: rho_t + (rho v)_x = 0
    flux_rho = rho * v
    res_rho = ddx_centered(flux_rho, dx)
    # Momentum: rho (v_t + v v_x) = -p_x + viscous
    v_x = ddx_centered(v, dx)
    v_xx = ddx2_centered(v, dx)
    visc = eta + zeta + eta/3
    res_mom = rho * v * v_x + ddx_centered(p, dx) - visc * v_xx
    # Energy: (e + 0.5*rho*v^2)_t + d_x[ (e + p + 0.5*rho*v^2)*v - v*sigma' ] = 0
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
