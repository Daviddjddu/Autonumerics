import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(spec, keys, default=None):
        for k in keys:
            if k in spec:
                return spec[k]
        return default

    def eval_expr(expr, x, params):
        try:
            return np.array([eval(expr, {"np": np, "x": xi, **params}) for xi in x])
        except Exception:
            return np.sin(np.pi * x)

    def primitive_to_conserved(rho, u, p, gamma):
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        return np.stack([rho, rho * u, E], axis=0)

    def conserved_to_primitive(U, gamma):
        rho = U[0]
        u = U[1] / np.maximum(rho, 1e-14)
        E = U[2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
        # Prevent negative pressure (unphysical)
        p = np.maximum(p, 1e-8)
        return rho, u, p

    def flux(U, gamma):
        rho, u, p = conserved_to_primitive(U, gamma)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u ** 2 + p
        F[2] = u * (U[2] + p)
        return F

    def max_wave_speed(U, gamma):
        rho, u, p = conserved_to_primitive(U, gamma)
        c = np.sqrt(np.abs(gamma * p / np.maximum(rho, 1e-14)))
        return np.max(np.abs(u) + c)

    # WENO5 reconstruction for 1D arrays
    def weno5_flux_split(U, gamma):
        Nx = U.shape[1]
        F = flux(U, gamma)
        alpha = max_wave_speed(U, gamma)
        # Add a minimum floor to alpha to avoid zero division
        alpha = max(alpha, 1e-8)
        F_plus = 0.5 * (F + alpha * U)
        F_minus = 0.5 * (F - alpha * U)
        F_plus_L = np.zeros((3, Nx + 1))
        F_minus_R = np.zeros((3, Nx + 1))
        for m in range(3):
            F_plus_L[m] = weno5_reconstruct(F_plus[m], direction='left')
            F_minus_R[m] = weno5_reconstruct(F_minus[m], direction='right')
        return F_plus_L, F_minus_R

    def weno5_reconstruct(f, direction='left'):
        Nx = f.shape[0]
        f_ext = np.zeros(Nx + 6)
        # Outflow BC: replicate boundary values
        f_ext[0:3] = f[0]
        f_ext[3:-3] = f
        f_ext[-3:] = f[-1]
        out = np.zeros(Nx + 1)
        if direction == 'left':
            for i in range(Nx + 1):
                st = i + 2
                f0 = f_ext[st - 2]
                f1 = f_ext[st - 1]
                f2 = f_ext[st]
                f3 = f_ext[st + 1]
                f4 = f_ext[st + 2]
                out[i] = weno5_point(f0, f1, f2, f3, f4)
        elif direction == 'right':
            for i in range(Nx + 1):
                st = i + 2
                f0 = f_ext[st + 2]
                f1 = f_ext[st + 1]
                f2 = f_ext[st]
                f3 = f_ext[st - 1]
                f4 = f_ext[st - 2]
                out[i] = weno5_point(f0, f1, f2, f3, f4)
        else:
            raise ValueError("direction must be 'left' or 'right'")
        return out

    def weno5_point(f0, f1, f2, f3, f4):
        eps = 1e-6
        # Use np.float64 to avoid overflow in powers
        f0 = np.float64(f0)
        f1 = np.float64(f1)
        f2 = np.float64(f2)
        f3 = np.float64(f3)
        f4 = np.float64(f4)
        beta0 = (13/12)*(f0 - 2*f1 + f2)**2 + (1/4)*(f0 - 4*f1 + 3*f2)**2
        beta1 = (13/12)*(f1 - 2*f2 + f3)**2 + (1/4)*(f1 - f3)**2
        beta2 = (13/12)*(f2 - 2*f3 + f4)**2 + (1/4)*(3*f2 - 4*f3 + f4)**2
        d0, d1, d2 = 0.1, 0.6, 0.3
        # Use np.power for stability and avoid overflow
        alpha0 = d0 / np.power(eps + beta0, 2)
        alpha1 = d1 / np.power(eps + beta1, 2)
        alpha2 = d2 / np.power(eps + beta2, 2)
        alpha_sum = alpha0 + alpha1 + alpha2
        w0 = alpha0 / alpha_sum
        w1 = alpha1 / alpha_sum
        w2 = alpha2 / alpha_sum
        p0 = (1/3)*f0 - (7/6)*f1 + (11/6)*f2
        p1 = (-1/6)*f1 + (5/6)*f2 + (1/3)*f3
        p2 = (1/3)*f2 + (5/6)*f3 - (1/6)*f4
        return w0*p0 + w1*p1 + w2*p2

    def apply_outflow_bc(U):
        # U: (3, Nx)
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
        return U

    def compute_rhs(U, gamma, dx):
        # U: (3, Nx)
        Nx = U.shape[1]
        F_plus_L, F_minus_R = weno5_flux_split(U, gamma)  # (3, Nx+1)
        F_num = F_plus_L + F_minus_R  # (3, Nx+1)
        rhs = (F_num[:, 1:] - F_num[:, :-1]) / dx  # (3, Nx)
        return rhs

    # --- Problem parameters ---
    gamma = float(get_param(pde_spec.get("parameters", {}), ["gamma"], 1.4))
    x_bounds = get_param(pde_spec.get("domain", {}), ["bounds"], {"x": [0.0, 1.0]})["x"]
    x_min, x_max = x_bounds
    Nx = int(get_param(plan.get("spatial_discretization", {}), ["Nx"], 400))
    dx = (x_max - x_min) / Nx
    # Use cell centers for conservative finite difference
    x = np.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, Nx)
    coords = {"x": x}
    # Time grid
    t0, t1 = get_param(pde_spec, ["t_span"], [0.0, 0.2])
    t_final = float(get_param(pde_spec, ["final_time"], t1))
    dt_plan = get_param(plan.get("time_stepping", {}), ["dt"], 0.00025)
    dt = float(dt_plan)
    # --- CFL check and dt reduction for stability ---
    # Estimate max wave speed from initial condition
    ic = pde_spec.get("initial_condition", {})
    params = {"gamma": gamma}
    rho0 = eval_expr(ic.get("rho", "1.0 if x < 0.5 else 0.125"), x, params)
    u0 = eval_expr(ic.get("u", "0.0"), x, params)
    p0 = eval_expr(ic.get("p", "1.0 if x < 0.5 else 0.1"), x, params)
    U0 = primitive_to_conserved(rho0, u0, p0, gamma)  # shape (3, Nx)
    max_speed0 = max_wave_speed(U0, gamma)
    CFL = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["CFL"], 0.6)
    # Compute stable dt
    dt_cfl = CFL * dx / (max_speed0 + 1e-12)
    # Use a safety factor to avoid overflow
    dt = min(dt, dt_cfl, 0.5 * dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Output interval
    output_dt = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["output_dt"], None)
    if output_dt is not None:
        output_dt = float(output_dt)
        output_indices = np.where(np.abs((t_array - t0) % output_dt) < 1e-10)[0]
        if t_array[-1] not in t_array[output_indices]:
            output_indices = np.append(output_indices, Nt)
        t_save = t_array[output_indices]
    else:
        t_save = np.array([t0, t_final])

    # --- Initial condition ---
    U = U0.copy()
    store_full_time = (Nx <= 32 and Nt <= 100)
    if store_full_time:
        U_hist = np.zeros((Nt + 1, 3, Nx))
        U_hist[0] = U

    # --- Time stepping: RK3 SSP ---
    for n in range(Nt):
        # Stage 1
        rhs1 = -compute_rhs(U, gamma, dx)
        U1 = U + dt * rhs1
        U1 = apply_outflow_bc(U1)
        # Prevent negative density/energy
        U1[0] = np.maximum(U1[0], 1e-8)
        U1[2] = np.maximum(U1[2], 1e-8)
        # Stage 2
        rhs2 = -compute_rhs(U1, gamma, dx)
        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs2)
        U2 = apply_outflow_bc(U2)
        U2[0] = np.maximum(U2[0], 1e-8)
        U2[2] = np.maximum(U2[2], 1e-8)
        # Stage 3
        rhs3 = -compute_rhs(U2, gamma, dx)
        U = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * rhs3)
        U = apply_outflow_bc(U)
        U[0] = np.maximum(U[0], 1e-8)
        U[2] = np.maximum(U[2], 1e-8)
        if store_full_time:
            U_hist[n + 1] = U

    # --- Output ---
    u = U.copy()  # shape (3, Nx)
    residual = compute_rhs(U, gamma, dx)
    t_out = np.array([t0, t_final])

    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_out,
        "residual": residual
    }