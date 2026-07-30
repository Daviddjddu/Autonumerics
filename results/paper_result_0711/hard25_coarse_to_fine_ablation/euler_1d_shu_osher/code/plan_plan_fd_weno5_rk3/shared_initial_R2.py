import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(dct, keys, default=None):
        for k in keys:
            if k in dct:
                return dct[k]
        return default

    def initial_condition(x, gamma):
        # Piecewise initial condition for Shu-Osher
        rho = np.where(x < -4, 3.857143, 1 + 0.2 * np.sin(5 * x))
        u = np.where(x < -4, 2.629369, 0.0)
        p = np.where(x < -4, 10.333333, 1.0)
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        U = np.stack([rho, rho * u, E], axis=-1)
        return U

    def primitive_vars(U, gamma):
        rho = U[..., 0]
        u = U[..., 1] / np.maximum(rho, 1e-14)
        E = U[..., 2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
        return rho, u, p

    def flux(U, gamma):
        rho, u, p = primitive_vars(U, gamma)
        F = np.empty_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u ** 2 + p
        F[..., 2] = u * (U[..., 2] + p)
        return F

    def max_wave_speed(U, gamma):
        rho, u, p = primitive_vars(U, gamma)
        c = np.sqrt(np.abs(gamma * p / np.maximum(rho, 1e-14)))
        return np.max(np.abs(u) + c)

    # WENO5 reconstruction for 1D arrays, componentwise
    def weno5_fluxsplit(U, gamma):
        # Lax-Friedrichs flux splitting
        F = flux(U, gamma)
        alpha = max_wave_speed(U, gamma)
        F_plus = 0.5 * (F + alpha * U)
        F_minus = 0.5 * (F - alpha * U)
        return F_plus, F_minus

    def weno5_reconstruct(F, direction='left'):
        # F shape: (Nx, nvars)
        # Returns reconstructed interface fluxes at i+1/2 (length Nx+1, nvars)
        Nx, nvars = F.shape
        F_ext = np.zeros((Nx + 6, nvars))
        F_ext[3:-3] = F
        # Outflow BC: replicate boundary values
        F_ext[:3] = F[0]
        F_ext[-3:] = F[-1]
        # Stencils: i in [0, Nx], reconstruct at i+1/2
        fluxes = np.zeros((Nx + 1, nvars))
        for var in range(nvars):
            f = F_ext[:, var]
            if direction == 'left':
                # Left-biased (for F_plus)
                for i in range(Nx + 1):
                    f0 = f[i    ]
                    f1 = f[i + 1]
                    f2 = f[i + 2]
                    f3 = f[i + 3]
                    f4 = f[i + 4]
                    # Smoothness indicators beta
                    beta0 = (13/12)*(f0 - 2*f1 + f2)**2 + (1/4)*(f0 - 4*f1 + 3*f2)**2
                    beta1 = (13/12)*(f1 - 2*f2 + f3)**2 + (1/4)*(f1 - f3)**2
                    beta2 = (13/12)*(f2 - 2*f3 + f4)**2 + (1/4)*(3*f2 - 4*f3 + f4)**2
                    eps = 1e-6
                    alpha0 = 0.1 / (eps + beta0)**2
                    alpha1 = 0.6 / (eps + beta1)**2
                    alpha2 = 0.3 / (eps + beta2)**2
                    alphasum = alpha0 + alpha1 + alpha2
                    w0 = alpha0 / alphasum
                    w1 = alpha1 / alphasum
                    w2 = alpha2 / alphasum
                    f_hat = (w0 * (2*f0 - 7*f1 + 11*f2)/6 +
                             w1 * (-f1 + 5*f2 + 2*f3)/6 +
                             w2 * (2*f2 + 5*f3 - f4)/6)
                    fluxes[i, var] = f_hat
            else:
                # Right-biased (for F_minus)
                for i in range(Nx + 1):
                    f0 = f[i + 4]
                    f1 = f[i + 3]
                    f2 = f[i + 2]
                    f3 = f[i + 1]
                    f4 = f[i    ]
                    beta0 = (13/12)*(f0 - 2*f1 + f2)**2 + (1/4)*(f0 - 4*f1 + 3*f2)**2
                    beta1 = (13/12)*(f1 - 2*f2 + f3)**2 + (1/4)*(f1 - f3)**2
                    beta2 = (13/12)*(f2 - 2*f3 + f4)**2 + (1/4)*(3*f2 - 4*f3 + f4)**2
                    eps = 1e-6
                    alpha0 = 0.1 / (eps + beta0)**2
                    alpha1 = 0.6 / (eps + beta1)**2
                    alpha2 = 0.3 / (eps + beta2)**2
                    alphasum = alpha0 + alpha1 + alpha2
                    w0 = alpha0 / alphasum
                    w1 = alpha1 / alphasum
                    w2 = alpha2 / alphasum
                    f_hat = (w0 * (2*f0 - 7*f1 + 11*f2)/6 +
                             w1 * (-f1 + 5*f2 + 2*f3)/6 +
                             w2 * (2*f2 + 5*f3 - f4)/6)
                    fluxes[i, var] = f_hat
        return fluxes

    def compute_rhs(U, dx, gamma):
        # U shape: (Nx, 3)
        F_plus, F_minus = weno5_fluxsplit(U, gamma)
        # Reconstruct interface fluxes
        Fp_int = weno5_reconstruct(F_plus, direction='left')   # shape (Nx+1, 3)
        Fm_int = weno5_reconstruct(F_minus, direction='right') # shape (Nx+1, 3)
        # Total numerical flux at interfaces
        F_num = Fp_int + Fm_int
        # Outflow BC: replicate boundary values for ghost cells (already handled in extension)
        # Compute flux difference
        rhs = -(F_num[1:] - F_num[:-1]) / dx
        return rhs

    def apply_outflow_bc(U):
        # Replicate boundary values at both ends (outflow/zero-gradient)
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    # --- Problem parameters ---
    gamma = float(get_param(pde_spec.get("parameters", {}), ["gamma"], 1.4))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-5.0, 5.0])
    Nx = int(get_param(plan.get("spatial_discretization", {}), ["Nx"], 400))
    t0, t_final = pde_spec.get("t_span", [0.0, 1.8])
    # Enforce explicit time interval from PDE spec
    t_final = float(t_final)
    dt_plan = get_param(plan.get("time_stepping", {}), ["dt"], 0.0025)
    output_dt = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["output_dt"], 0.01)
    CFL = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["CFL"], 0.6)
    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # --- Initial condition ---
    U = initial_condition(x, gamma)
    U = U.astype(float)
    # --- Time stepping ---
    t = t0
    t_array = [t0]
    output_times = [t0]
    U_save = [U.copy()]
    Nt_max = int(np.ceil((t_final - t0) / dt_plan)) + 2
    # Estimate max wave speed for dt safety
    maxspeed = max_wave_speed(U, gamma)
    dt_cfl = CFL * dx / (maxspeed + 1e-14)
    dt = min(dt_plan, dt_cfl)
    # Adjust dt to hit t_final exactly
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    # Only store output at output_dt intervals
    save_every = max(1, int(np.round(output_dt / dt)))
    # --- Main time loop ---
    for n in range(Nt):
        # SSP-RK3
        U0 = U.copy()
        U = apply_outflow_bc(U)
        k1 = compute_rhs(U, dx, gamma)
        U1 = U0 + dt * k1
        U1 = apply_outflow_bc(U1)
        k2 = compute_rhs(U1, dx, gamma)
        U2 = 0.75 * U0 + 0.25 * (U1 + dt * k2)
        U2 = apply_outflow_bc(U2)
        k3 = compute_rhs(U2, dx, gamma)
        U = (U0 + 2 * (U2 + dt * k3)) / 3
        U = apply_outflow_bc(U)
        t += dt
        if (n + 1) % save_every == 0 or np.isclose(t, t_final) or t > t_final:
            t_array.append(t)
            output_times.append(t)
            U_save.append(U.copy())
        if t >= t_final - 1e-10:
            break
    # --- Output selection ---
    # Only return final state (no full time history)
    U_final = U.copy()
    t_array = np.array([t0, t]) if len(t_array) < 2 else np.array(t_array)
    # --- Residual computation ---
    # Residual: discrete PDE operator at final state
    rhs_final = compute_rhs(U_final, dx, gamma)
    # Pad residual to match U shape (since rhs is (Nx, 3))
    residual = rhs_final.copy()
    # For time-dependent, can estimate time derivative as (U_final - U_prev)/dt
    if len(U_save) >= 2:
        U_prev = U_save[-2]
        time_residual = (U_final - U_prev) / dt
        # Residual: time_residual + spatial_rhs (should be ~0)
        residual = time_residual + compute_rhs(U_final, dx, gamma)
    # --- Output formatting ---
    # Return only density as 'u' for scoring (shape (Nx,))
    u = U_final[:, 0]
    residual = residual[:, 0]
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
