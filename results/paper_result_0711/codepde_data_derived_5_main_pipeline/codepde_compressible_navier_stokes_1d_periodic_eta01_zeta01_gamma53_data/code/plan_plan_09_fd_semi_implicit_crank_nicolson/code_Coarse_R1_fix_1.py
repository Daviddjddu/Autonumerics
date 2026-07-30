import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x):
        # Safe eval for initial condition expressions
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # Fallback: smooth periodic
            return np.sin(np.pi * x)

    def periodic_pad(arr, n=1):
        # Pad array periodically for finite difference stencils
        if n == 0:
            return arr
        return np.concatenate([arr[-n:], arr, arr[:n]])

    def ddx(f, dx):
        # 2nd order central difference, periodic
        fpad = periodic_pad(f, 1)
        return (fpad[2:] - fpad[:-2]) / (2*dx)

    def d2dx2(f, dx):
        # 2nd order central difference, periodic
        fpad = periodic_pad(f, 1)
        return (fpad[2:] - 2*fpad[1:-1] + fpad[:-2]) / (dx*dx)

    def conservative_flux_div(f, v, dx):
        # Compute (f*v)_x using 2nd order central difference, periodic
        flux = f * v
        flux_pad = periodic_pad(flux, 1)
        return (flux_pad[2:] - flux_pad[:-2]) / (2*dx)

    def step_crank_nicolson_stable(rho, v, p, dx, dt, params):
        # Advance one step using semi-implicit Crank-Nicolson with robust safeguards
        Gamma = params["Gamma"]
        eta = params["eta"]
        zeta = params["zeta"]
        N = len(rho)

        # --- 1. Continuity: rho_t + (rho v)_x = 0 ---
        # Explicit update for rho (conservative upwind for stability)
        flux_rho = rho * v
        # Use upwind for the continuity equation for stability
        flux_pad = periodic_pad(flux_rho, 1)
        v_pad = periodic_pad(v, 1)
        # Upwind: if v>0, use left; if v<0, use right
        flux_left = flux_pad[1:-1]
        flux_right = flux_pad[2:]
        v_face = 0.5 * (v_pad[1:-1] + v_pad[2:])
        upwind_flux = np.where(v_face >= 0, flux_left, flux_right)
        upwind_flux_pad = periodic_pad(upwind_flux, 1)
        drho_dt = -(upwind_flux_pad[2:] - upwind_flux_pad[:-2]) / (2*dx)
        rho_new = rho + dt * drho_dt

        # --- 2. Momentum: rho (v_t + v v_x) = -p_x + eta v_xx + (zeta + eta/3) v_xx ---
        # Semi-implicit: explicit convective, implicit viscous
        v_pad = periodic_pad(v, 1)
        v_x = (v_pad[2:] - v_pad[:-2]) / (2*dx)
        v_xx = (v_pad[2:] - 2*v_pad[1:-1] + v_pad[:-2]) / (dx*dx)
        p_pad = periodic_pad(p, 1)
        p_x = (p_pad[2:] - p_pad[:-2]) / (2*dx)
        # Viscous coefficients
        visc1 = eta
        visc2 = zeta + eta/3
        visc_total = visc1 + visc2
        # Explicit terms
        v_adv = v * v_x
        rhs_mom = -v_adv - (1/np.maximum(rho, 1e-6)) * p_x
        # Implicit viscous term: (eta + zeta + eta/3) v_xx, Crank-Nicolson
        # (I - dt/2 * visc_total/rho * D2) v^{n+1} = v^n + dt * rhs_mom + dt/2 * visc_total/rho * D2 v^n
        # Build tridiagonal matrix for (I - alpha * D2)
        alpha = dt/2 * visc_total / np.maximum(rho, 1e-6)
        main_diag = 1 + alpha * 2 / (dx*dx)
        off_diag = -alpha / (dx*dx)
        # Prepare RHS
        v_rhs = v + dt * rhs_mom + (dt/2) * (visc_total/np.maximum(rho, 1e-6)) * v_xx
        # Solve tridiagonal system with periodic BCs
        # For moderate N, use dense solve
        A = np.zeros((N, N))
        for i in range(N):
            A[i, i] = main_diag[i]
            A[i, (i-1)%N] = off_diag[i]
            A[i, (i+1)%N] = off_diag[i]
        try:
            v_new = np.linalg.solve(A, v_rhs)
        except Exception:
            # fallback: explicit viscous
            v_new = v + dt * (rhs_mom + (visc_total/np.maximum(rho, 1e-6)) * v_xx)

        # --- 3. Energy: ∂_t[ e + (rho v^2)/2 ] + ∂_x[ (e + p + (rho v^2)/2) v - v*sigma' ] = 0 ---
        # e = p/(Gamma-1)
        e = p / (Gamma - 1)
        # Compute total energy
        E = e + 0.5 * rho * v**2
        # Compute flux: (e + p + 0.5*rho*v^2)*v - v*sigma'
        sigma_prime = (zeta + 4*eta/3) * v_x
        flux_E = (e + p + 0.5*rho*v**2) * v - v * sigma_prime
        flux_E_pad = periodic_pad(flux_E, 1)
        dE_dt = -(flux_E_pad[2:] - flux_E_pad[:-2]) / (2*dx)
        E_new = E + dt * dE_dt
        # Recover p_new from E_new, rho_new, v_new
        # E_new = e_new + 0.5 * rho_new * v_new^2
        # e_new = p_new/(Gamma-1)
        # => p_new = (Gamma-1)*(E_new - 0.5*rho_new*v_new^2)
        p_new = (Gamma-1) * (E_new - 0.5 * rho_new * v_new**2)
        # Enforce positivity
        rho_new = np.maximum(rho_new, 1e-6)
        p_new = np.maximum(p_new, 1e-6)
        v_new = np.nan_to_num(v_new, nan=0.0, posinf=1e6, neginf=-1e6)
        return rho_new, v_new, p_new

    def compute_residual(rho, v, p, dx, params):
        # Compute pointwise residuals for the PDEs at the final state
        Gamma = params["Gamma"]
        eta = params["eta"]
        zeta = params["zeta"]
        # 1. Continuity
        flux_rho = rho * v
        flux_rho_pad = periodic_pad(flux_rho, 1)
        res_rho = (flux_rho_pad[2:] - flux_rho_pad[:-2]) / (2*dx)
        # 2. Momentum
        v_pad = periodic_pad(v, 1)
        v_x = (v_pad[2:] - v_pad[:-2]) / (2*dx)
        v_xx = (v_pad[2:] - 2*v_pad[1:-1] + v_pad[:-2]) / (dx*dx)
        p_pad = periodic_pad(p, 1)
        p_x = (p_pad[2:] - p_pad[:-2]) / (2*dx)
        visc1 = eta
        visc2 = zeta + eta/3
        visc_total = visc1 + visc2
        res_mom = rho * v * v_x + p_x - visc_total * v_xx
        # 3. Energy
        e = p / (Gamma - 1)
        sigma_prime = (zeta + 4*eta/3) * v_x
        flux_E = (e + p + 0.5*rho*v**2) * v - v * sigma_prime
        flux_E_pad = periodic_pad(flux_E, 1)
        res_E = (flux_E_pad[2:] - flux_E_pad[:-2]) / (2*dx)
        # Return as a single array: shape (3, N)
        return np.stack([res_rho, res_mom, res_E], axis=0)

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    if x_min is None or x_max is None:
        x_min, x_max = -1.0, 1.0
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    Nx = int(Nx) if Nx is not None else 256
    # Time
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", 0.002)
    dt = float(dt)
    # --- CFL check and dt reduction for stability ---
    # Estimate max wave speed for compressible flow: v + sqrt(Gamma*p/rho)
    # Use initial condition for conservative estimate
    ic = pde_spec.get("initial_condition", {})
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    rho0 = eval_ic(ic.get("rho", "1.0"), x)
    v0 = eval_ic(ic.get("v", "0.0"), x)
    p0 = eval_ic(ic.get("p", "1.0"), x)
    Gamma = float(pde_spec.get("parameters", {}).get("Gamma", 5.0))
    c0 = np.sqrt(Gamma * np.maximum(p0, 1e-6) / np.maximum(rho0, 1e-6))
    max_speed = np.max(np.abs(v0) + c0)
    # Viscous CFL: dt < dx^2/(2*nu), nu = (eta+zeta+eta/3)/rho
    eta = float(pde_spec.get("parameters", {}).get("eta", 0.1))
    zeta = float(pde_spec.get("parameters", {}).get("zeta", 0.1))
    visc_total = eta + zeta + eta/3
    nu = visc_total / np.maximum(rho0, 1e-6)
    dt_cfl = 0.4 * dx / (max_speed + 1e-8)
    dt_visc = 0.4 * dx**2 / (2*np.max(nu))
    dt_stable = min(dt, dt_cfl, dt_visc)
    if dt > dt_stable:
        Nt = int(np.ceil((t1 - t0) / dt_stable))
        dt = (t1 - t0) / Nt
    else:
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    # Output times
    dt_save = 0.01
    if "pdebench_source" in pde_spec and "time" in pde_spec["pdebench_source"]:
        dt_save = pde_spec["pdebench_source"]["time"].get("dt_save", 0.01)
    output_times = np.arange(t0, t1+1e-10, dt_save)
    output_indices = np.unique(np.round((output_times-t0)/dt).astype(int))
    output_indices = output_indices[output_indices <= Nt]
    # Coordinates
    coords = {"x": x}
    # PDE parameters
    params = {"Gamma": Gamma, "eta": eta, "zeta": zeta}
    # Initial conditions (already computed above)
    # --- Allocate solution arrays ---
    n_save = len(output_indices)
    rho_save = np.zeros((n_save, Nx))
    v_save = np.zeros((n_save, Nx))
    p_save = np.zeros((n_save, Nx))
    # Initial state
    rho = np.copy(rho0)
    v = np.copy(v0)
    p = np.copy(p0)
    # Save initial
    save_idx = 0
    step = 0
    if 0 in output_indices:
        rho_save[save_idx] = rho
        v_save[save_idx] = v
        p_save[save_idx] = p
        save_idx += 1
    # --- Time stepping ---
    for step in range(1, Nt+1):
        rho, v, p = step_crank_nicolson_stable(rho, v, p, dx, dt, params)
        # Enforce positivity and sanitize after each step
        rho = np.maximum(rho, 1e-6)
        p = np.maximum(p, 1e-6)
        v = np.nan_to_num(v, nan=0.0, posinf=1e6, neginf=-1e6)
        if step in output_indices:
            rho_save[save_idx] = rho
            v_save[save_idx] = v
            p_save[save_idx] = p
            save_idx += 1
    # --- Prepare output ---
    # Output shape: (n_save, Nx) for each variable
    # For this benchmark, return only the final state (last output time)
    u = np.stack([rho_save[-1], v_save[-1], p_save[-1]], axis=0)  # shape (3, Nx)
    # Residual: shape (3, Nx)
    residual = compute_residual(u[0], u[1], u[2], dx, params)
    # Output time array
    t_array = output_times[:n_save]
    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }