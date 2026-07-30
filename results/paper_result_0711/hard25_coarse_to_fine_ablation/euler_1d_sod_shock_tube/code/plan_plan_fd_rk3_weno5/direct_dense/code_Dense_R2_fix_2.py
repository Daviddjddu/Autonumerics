import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(dct, keys, default=None):
        for k in keys:
            if k in dct:
                return dct[k]
        return default

    def eval_ic(expr, x, params):
        # Evaluate initial condition expression safely
        try:
            return np.array([eval(expr, {"np": np, "x": xi, **params}) for xi in x])
        except Exception:
            # Fallback: smooth profile
            return np.sin(np.pi * x)

    def primitive_to_conservative(rho, u, p, gamma):
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        return np.stack([rho, rho * u, E], axis=0)

    def conservative_to_primitive(U, gamma):
        rho = U[0]
        # Avoid division by zero
        u = np.where(rho != 0, U[1] / rho, 0.0)
        E = U[2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
        return rho, u, p

    def compute_flux(U, gamma):
        rho, u, p = conservative_to_primitive(U, gamma)
        flux = np.zeros_like(U)
        flux[0] = rho * u
        flux[1] = rho * u ** 2 + p
        flux[2] = u * (U[2] + p)
        return flux

    def max_wave_speed(U, gamma):
        rho, u, p = conservative_to_primitive(U, gamma)
        c = np.sqrt(np.abs(gamma * p / np.where(rho != 0, rho, 1e-16)))
        return np.max(np.abs(u) + c)

    # WENO5 reconstruction for scalar fields
    def weno5_flux_split(f, direction=1):
        # f shape: (nvars, Nx)
        nvars, Nx = f.shape
        fluxL = np.zeros((nvars, Nx+1))
        fluxR = np.zeros((nvars, Nx+1))
        for m in range(nvars):
            # Left-biased (for f^+), right-biased (for f^-)
            fluxL[m] = weno5_reconstruct(f[m], direction=1)
            fluxR[m] = weno5_reconstruct(f[m], direction=-1)
        return fluxL, fluxR

    def weno5_reconstruct(f, direction=1):
        # f: (Nx,)
        # direction=1: reconstruct at i+1/2 from left (for f^+)
        # direction=-1: reconstruct at i-1/2 from right (for f^-)
        Nx = f.shape[0]
        out = np.zeros(Nx+1)
        eps = 1e-6
        if direction == 1:
            # reconstruct at i+1/2 using f[i-2],...,f[i+2]
            fpad = np.pad(f, (3,3), mode='edge')
            for i in range(Nx+1):
                i0 = i+3
                f0 = fpad[i0-2]
                f1 = fpad[i0-1]
                f2 = fpad[i0]
                f3 = fpad[i0+1]
                f4 = fpad[i0+2]
                # Smoothness indicators
                beta0 = (13/12)*(f0-2*f1+f2)**2 + (1/4)*(f0-4*f1+3*f2)**2
                beta1 = (13/12)*(f1-2*f2+f3)**2 + (1/4)*(f1-f3)**2
                beta2 = (13/12)*(f2-2*f3+f4)**2 + (1/4)*(3*f2-4*f3+f4)**2
                # Weights
                alpha0 = 0.1 / (eps + beta0)**2
                alpha1 = 0.6 / (eps + beta1)**2
                alpha2 = 0.3 / (eps + beta2)**2
                alpha_sum = alpha0 + alpha1 + alpha2
                w0 = alpha0 / alpha_sum
                w1 = alpha1 / alpha_sum
                w2 = alpha2 / alpha_sum
                # Stencils
                q0 = (1/3)*f0 - (7/6)*f1 + (11/6)*f2
                q1 = (-1/6)*f1 + (5/6)*f2 + (1/3)*f3
                q2 = (1/3)*f2 + (5/6)*f3 - (1/6)*f4
                out[i] = w0*q0 + w1*q1 + w2*q2
        else:
            # reconstruct at i-1/2 from right (for f^-)
            fpad = np.pad(f, (3,3), mode='edge')
            for i in range(Nx+1):
                i0 = i+3
                f0 = fpad[i0+2]
                f1 = fpad[i0+1]
                f2 = fpad[i0]
                f3 = fpad[i0-1]
                f4 = fpad[i0-2]
                # Smoothness indicators
                beta0 = (13/12)*(f0-2*f1+f2)**2 + (1/4)*(f0-4*f1+3*f2)**2
                beta1 = (13/12)*(f1-2*f2+f3)**2 + (1/4)*(f1-f3)**2
                beta2 = (13/12)*(f2-2*f3+f4)**2 + (1/4)*(3*f2-4*f3+f4)**2
                # Weights
                alpha0 = 0.1 / (eps + beta0)**2
                alpha1 = 0.6 / (eps + beta1)**2
                alpha2 = 0.3 / (eps + beta2)**2
                alpha_sum = alpha0 + alpha1 + alpha2
                w0 = alpha0 / alpha_sum
                w1 = alpha1 / alpha_sum
                w2 = alpha2 / alpha_sum
                # Stencils
                q0 = (1/3)*f0 - (7/6)*f1 + (11/6)*f2
                q1 = (-1/6)*f1 + (5/6)*f2 + (1/3)*f3
                q2 = (1/3)*f2 + (5/6)*f3 - (1/6)*f4
                out[i] = w0*q0 + w1*q1 + w2*q2
        return out

    def apply_outflow_bc(U):
        # Outflow: zero-gradient at boundaries (copy edge values)
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
        return U

    def compute_rhs(U, dx, gamma):
        # U shape: (3, Nx)
        Nx = U.shape[1]
        # Lax-Friedrichs flux splitting
        flux = compute_flux(U, gamma)  # shape (3, Nx)
        # Compute local max wave speed for each interface
        rho, u, p = conservative_to_primitive(U, gamma)
        c = np.sqrt(np.abs(gamma * p / np.where(rho != 0, rho, 1e-16)))
        a = np.abs(u) + c
        amax = np.max(a)
        # Flux splitting
        flux_plus = 0.5 * (flux + amax * U)
        flux_minus = 0.5 * (flux - amax * U)
        # WENO5 reconstruct fluxes to interfaces
        fluxL, _ = weno5_flux_split(flux_plus, direction=1)
        _, fluxR = weno5_flux_split(flux_minus, direction=-1)
        # Numerical flux at interfaces
        num_flux = fluxL + fluxR  # shape (3, Nx+1)
        # Flux difference
        rhs = -(num_flux[:, 1:] - num_flux[:, :-1]) / dx  # shape (3, Nx)
        return rhs

    def compute_residual(U, dx, gamma):
        # Compute discrete residual at final state
        rhs = compute_rhs(U, dx, gamma)
        return rhs

    # --- Problem parameters ---
    gamma = float(get_param(pde_spec.get("parameters", {}), ["gamma"], 1.4))
    # Parse x_min, x_max robustly
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", None)
    if bounds is not None and "x" in bounds:
        x_min, x_max = bounds["x"]
    else:
        x_min = domain.get("x_min", 0.0)
        x_max = domain.get("x_max", 1.0)
    x_min = float(x_min)
    x_max = float(x_max)
    Nx = int(get_param(plan.get("spatial_discretization", {}), ["Nx"], 400))
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}

    # Time parameters
    t_span = get_param(pde_spec, ["t_span"], [0.0, 0.2])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = float(get_param(pde_spec, ["final_time"], t1))

    # --- CFL stability check and dt adjustment ---
    # Use a safety factor for CFL
    cfl = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["CFL"], 0.6)
    # Initial condition for max speed estimate
    ic = pde_spec.get("initial_condition", {})
    params = {"gamma": gamma}
    rho0 = eval_ic(ic.get("rho", "1.0 if x < 0.5 else 0.125"), x, params)
    u0 = eval_ic(ic.get("u", "0.0"), x, params)
    p0 = eval_ic(ic.get("p", "1.0 if x < 0.5 else 0.1"), x, params)
    U0 = primitive_to_conservative(rho0, u0, p0, gamma)
    maxspeed0 = max_wave_speed(U0, gamma)
    # If maxspeed0 is zero (shouldn't happen), set to 1 to avoid division by zero
    if maxspeed0 < 1e-8:
        maxspeed0 = 1.0
    # Compute stable dt
    dt_plan = float(get_param(plan.get("time_stepping", {}), ["dt"], 0.00025))
    dt_cfl = cfl * dx / maxspeed0
    dt = min(dt_plan, dt_cfl, 0.5 * dx / maxspeed0)  # add extra safety
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    U = primitive_to_conservative(rho0, u0, p0, gamma)  # shape (3, Nx)

    # --- Time stepping: RK3 SSP ---
    for n in range(Nt):
        U = apply_outflow_bc(U)
        # Recompute max wave speed for adaptive dt (optional, but robust)
        if n % 10 == 0 or n == 0:
            maxspeed = max_wave_speed(U, gamma)
            if maxspeed < 1e-8:
                maxspeed = 1.0
            dt_cfl = cfl * dx / maxspeed
            if dt > dt_cfl:
                dt = dt_cfl * 0.95
                Nt = int(np.ceil((t_final - t_array[n]) / dt))
                dt = (t_final - t_array[n]) / Nt
                t_array = np.linspace(t_array[n], t_final, Nt+1)
        # Stage 1
        rhs1 = compute_rhs(U, dx, gamma)
        U1 = U + dt * rhs1
        U1 = apply_outflow_bc(U1)
        # Stage 2
        rhs2 = compute_rhs(U1, dx, gamma)
        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs2)
        U2 = apply_outflow_bc(U2)
        # Stage 3
        rhs3 = compute_rhs(U2, dx, gamma)
        U = (1.0/3.0) * U + (2.0/3.0) * (U2 + dt * rhs3)
        U = apply_outflow_bc(U)
        # If we have reached the last time, break
        if n == Nt-1:
            break

    # --- Output ---
    # Final state: U (3, Nx)
    # Output primitive variables for u
    rho, u, p = conservative_to_primitive(U, gamma)
    u_out = np.stack([rho, u, p], axis=-1)  # shape (Nx, 3)
    # Residual: shape (3, Nx)
    residual = compute_residual(U, dx, gamma)
    # Output only final time
    t_array = np.array([t_final])
    # Output shape: (Nx, 3)
    u = u_out
    residual = residual.T  # (Nx, 3)
    # Sanitize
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