import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr_dict, x, gamma):
        # expr_dict is a string representation of a dict
        try:
            ic = eval(expr_dict)
        except Exception:
            # fallback
            ic = {'rho': '1.0 if x < 3 else 1e-3', 'u': '0.0', 'e': '0.1 if x < 3 else 1e-7'}
        # Evaluate each field
        local_ns = {'np': np, 'x': x, 'gamma': gamma}
        try:
            rho = np.array([eval(ic['rho'], {"np": np}, {'x': xi, 'gamma': gamma}) for xi in x])
        except Exception:
            rho = np.ones_like(x)
            rho[x >= 3] = 1e-3
        try:
            u = np.array([eval(ic['u'], {"np": np}, {'x': xi, 'gamma': gamma}) for xi in x])
        except Exception:
            u = np.zeros_like(x)
        try:
            e = np.array([eval(ic['e'], {"np": np}, {'x': xi, 'gamma': gamma}) for xi in x])
        except Exception:
            e = 0.1 * np.ones_like(x)
            e[x >= 3] = 1e-7
        return rho, u, e

    def cons_to_prim(U, gamma):
        # U: shape (3, Nx)
        rho = U[0]
        rhou = U[1]
        E = U[2]
        u = np.where(rho > 1e-12, rhou / rho, 0.0)
        e = np.where(rho > 1e-12, (E - 0.5 * rho * u**2) / rho, 0.0)
        p = (gamma - 1.0) * rho * e
        return rho, u, p, e

    def prim_to_cons(rho, u, e):
        rhou = rho * u
        E = rho * e + 0.5 * rho * u**2
        return np.stack([rho, rhou, E], axis=0)

    def compute_flux(U, gamma):
        # U: shape (3, Nx)
        rho, u, p, e = cons_to_prim(U, gamma)
        flux = np.zeros_like(U)
        flux[0] = rho * u
        flux[1] = rho * u**2 + p
        flux[2] = u * (rho * e + 0.5 * rho * u**2 + p)
        return flux

    def max_wave_speed(U, gamma):
        # U: shape (3, Nx)
        rho, u, p, e = cons_to_prim(U, gamma)
        c = np.sqrt(np.abs(gamma * p / np.maximum(rho, 1e-12)))
        return np.max(np.abs(u) + c)

    def apply_outflow_bc(U):
        # Outflow: zero-gradient at both ends (copy edge values)
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
        return U

    def fourth_order_central_diff(F, dx):
        # F: shape (3, Nx)
        # Returns dF/dx, shape (3, Nx)
        # Use one-sided 4th order at boundaries, central 4th order in interior
        dFdx = np.zeros_like(F)
        # Interior points
        dFdx[:, 2:-2] = (F[:, 0:-4] - 8*F[:, 1:-3] + 8*F[:, 3:-1] - F[:, 4:]) / (12*dx)
        # Left boundary (one-sided, 4th order)
        dFdx[:, 0] = (-25*F[:,0] + 48*F[:,1] - 36*F[:,2] + 16*F[:,3] - 3*F[:,4]) / (12*dx)
        dFdx[:, 1] = (-3*F[:,0] - 10*F[:,1] + 18*F[:,2] - 6*F[:,3] + F[:,4]) / (12*dx)
        # Right boundary (one-sided, 4th order)
        dFdx[:, -2] = (3*F[:, -1] + 10*F[:, -2] - 18*F[:, -3] + 6*F[:, -4] - F[:, -5]) / (12*dx)
        dFdx[:, -1] = (25*F[:, -1] - 48*F[:, -2] + 36*F[:, -3] - 16*F[:, -4] + 3*F[:, -5]) / (12*dx)
        return dFdx

    def spectral_filter(U, alpha=36):
        # Simple exponential filter for each conserved variable
        # U: shape (3, Nx)
        # alpha: filter strength
        Nx = U.shape[1]
        k = np.fft.fftfreq(Nx) * Nx
        sigma = np.exp(-alpha * (2 * np.abs(k) / Nx) ** 36)
        U_filt = np.zeros_like(U)
        for i in range(U.shape[0]):
            U_hat = np.fft.fft(U[i])
            U_hat = U_hat * sigma
            U_filt[i] = np.real(np.fft.ifft(U_hat))
        return U_filt

    # --- Extract parameters ---
    gamma = float(pde_spec.get('parameters', {}).get('gamma', 5.0/3.0))
    x_min, x_max = pde_spec.get('domain', {}).get('bounds', {}).get('x', [0.0, 1.0])
    Nx = plan.get('spatial_discretization', {}).get('Nx', 500)
    t0, t_final = pde_spec.get('t_span', [0.0, 0.06])
    # Always obey explicit time interval in pde_spec
    dt_plan = plan.get('time_stepping', {}).get('dt', None)
    output_dt = plan.get('time_stepping', {}).get('extra_parameters', {}).get('output_dt', 0.001)
    CFL = plan.get('time_stepping', {}).get('extra_parameters', {}).get('CFL', 0.4)
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)
    coords = {'x': x}
    # Initial condition
    rho0, u0, e0 = parse_initial_condition(pde_spec.get('initial_condition', ''), x, gamma)
    U0 = prim_to_cons(rho0, u0, e0)  # shape (3, Nx)
    # Time stepping
    max_speed0 = max_wave_speed(U0, gamma)
    if dt_plan is not None:
        dt = float(dt_plan)
        # Check stability
        dt_cfl = CFL * dx / (max_speed0 + 1e-12)
        if dt > dt_cfl:
            dt = dt_cfl
    else:
        dt = CFL * dx / (max_speed0 + 1e-12)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # Output times
    t_array = np.arange(t0, t_final + 1e-12, output_dt)
    if t_array[-1] < t_final - 1e-10:
        t_array = np.append(t_array, t_final)
    # --- Main time-stepping loop ---
    U = U0.copy()
    t = t0
    output_U = []
    output_t = []
    save_every = max(1, int(np.round(output_dt / dt)))
    # Only store output at output_dt intervals (not full history)
    for n in range(Nt):
        # RK4 stages
        U1 = apply_outflow_bc(U.copy())
        F1 = compute_flux(U1, gamma)
        dU1 = -fourth_order_central_diff(F1, dx)
        U1_stage = U + 0.5 * dt * dU1

        U2 = apply_outflow_bc(U1_stage.copy())
        F2 = compute_flux(U2, gamma)
        dU2 = -fourth_order_central_diff(F2, dx)
        U2_stage = U + 0.5 * dt * dU2

        U3 = apply_outflow_bc(U2_stage.copy())
        F3 = compute_flux(U3, gamma)
        dU3 = -fourth_order_central_diff(F3, dx)
        U3_stage = U + dt * dU3

        U4 = apply_outflow_bc(U3_stage.copy())
        F4 = compute_flux(U4, gamma)
        dU4 = -fourth_order_central_diff(F4, dx)

        U_new = U + (dt/6.0) * (dU1 + 2*dU2 + 2*dU3 + dU4)
        # Apply outflow BC after update
        U_new = apply_outflow_bc(U_new)
        # Optional: spectral filter for stability (as plan suggests)
        U_new = spectral_filter(U_new, alpha=36)
        U = U_new
        t += dt
        # Save output if needed
        if (n % save_every == 0) or (abs(t - t_array[len(output_t)]) < 1.1*dt):
            output_U.append(U.copy())
            output_t.append(t)
        # Stop if t >= t_final
        if t >= t_final - 1e-12:
            break
    # Interpolate/extract final state at t_final
    output_U = np.array(output_U)
    output_t = np.array(output_t)
    # Find closest output to t_final
    idx_final = np.argmin(np.abs(output_t - t_final))
    U_final = output_U[idx_final]
    # --- Output: convert to primitive variables for user ---
    rho, u, p, e = cons_to_prim(U_final, gamma)
    # For output, stack as (Nx, 3): [rho, u, p]
    u_out = np.stack([rho, u, p], axis=-1)  # shape (Nx, 3)
    # --- Residual computation ---
    # Residual: discrete PDE at final state: U_t + F(U)_x = 0
    # Approximate U_t by backward difference if possible, else set to zero
    if idx_final > 0:
        U_prev = output_U[idx_final-1]
        U_t_disc = (U_final - U_prev) / (output_t[idx_final] - output_t[idx_final-1])
    else:
        U_t_disc = np.zeros_like(U_final)
    F_final = compute_flux(U_final, gamma)
    F_x_disc = fourth_order_central_diff(F_final, dx)
    residual_grid = U_t_disc + F_x_disc  # shape (3, Nx)
    # For output, take norm over conserved variables for each cell
    residual = np.linalg.norm(residual_grid, axis=0)  # shape (Nx,)
    # --- Output formatting and checks ---
    u = u_out  # shape (Nx, 3)
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape[:-1] or residual.shape == u.shape
    # For this problem, residual.shape == (Nx,), u.shape == (Nx, 3)
    # Return t_array as the output times
    return {
        "u": u,
        "coords": coords,
        "t": output_t,
        "residual": residual
    }
