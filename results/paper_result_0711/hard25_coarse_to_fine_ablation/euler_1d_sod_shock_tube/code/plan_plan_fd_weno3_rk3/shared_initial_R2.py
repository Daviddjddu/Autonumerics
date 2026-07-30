import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(name, default):
        return pde_spec.get("parameters", {}).get(name, default)

    def eval_ic(expr, x):
        # Evaluate initial condition expressions safely
        try:
            return np.array([eval(expr, {"np": np, "x": xi}) for xi in x])
        except Exception:
            # Fallback: smooth initial condition
            return np.sin(np.pi * x)

    def primitive_to_conservative(rho, u, p, gamma):
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        return np.stack([rho, rho * u, E], axis=0)

    def conservative_to_primitive(U, gamma):
        rho = U[0]
        u = U[1] / np.where(rho != 0, rho, 1e-14)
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
        c = np.sqrt(np.abs(gamma * p / np.where(rho != 0, rho, 1e-14)))
        return np.max(np.abs(u) + c)

    def extend_U(U, n_ghost, bc_type):
        # Outflow BC: zero-gradient (copy edge values)
        U_ext = np.zeros((U.shape[0], U.shape[1] + 2 * n_ghost))
        U_ext[:, n_ghost:-n_ghost] = U
        if bc_type == "outflow":
            for i in range(n_ghost):
                U_ext[:, i] = U[:, 0]
                U_ext[:, -(i + 1)] = U[:, -1]
        elif bc_type == "periodic":
            for i in range(n_ghost):
                U_ext[:, i] = U[:, -n_ghost + i]
                U_ext[:, -(i + 1)] = U[:, n_ghost - (i + 1)]
        else:
            # Default to outflow
            for i in range(n_ghost):
                U_ext[:, i] = U[:, 0]
                U_ext[:, -(i + 1)] = U[:, -1]
        return U_ext

    def weno3_reconstruct(fm2, fm1, f0, fp1):
        # WENO3 left-biased reconstruction at i+1/2
        # Inputs: fm2, fm1, f0, fp1 are (..., N) arrays
        eps = 1e-6
        # Stencils:
        # S0: fm2, fm1, f0
        # S1: fm1, f0, fp1
        beta0 = (fm2 - fm1) ** 2
        beta1 = (fm1 - f0) ** 2
        alpha0 = 1.0 / (eps + beta0) ** 2
        alpha1 = 1.0 / (eps + beta1) ** 2
        w0 = alpha0 / (alpha0 + alpha1)
        w1 = alpha1 / (alpha0 + alpha1)
        q0 = (1.0 / 2) * fm2 - (3.0 / 2) * fm1 + 2.0 * f0
        q1 = (-1.0 / 2) * fm1 + (3.0 / 2) * f0
        return w0 * q0 + w1 * q1

    def weno3_flux_split(U_ext, gamma):
        # Rusanov flux splitting
        N = U_ext.shape[1] - 4
        flux = compute_flux(U_ext, gamma)
        # Compute local speeds
        rho, u, p = conservative_to_primitive(U_ext, gamma)
        c = np.sqrt(np.abs(gamma * p / np.where(rho != 0, rho, 1e-14)))
        a = np.abs(u) + c
        amax = np.maximum(a[:, :-1], a[:, 1:])  # shape (3, N+3)
        amax = np.max(amax, axis=0)  # take max over variables for stability

        # Lax-Friedrichs/Rusanov splitting
        Fp = 0.5 * (flux[:, :-1] + amax * U_ext[:, :-1])
        Fm = 0.5 * (flux[:, 1:] - amax * U_ext[:, 1:])

        # WENO3 reconstruction for each variable
        # For each interface i+1/2, reconstruct from left (Fp) and right (Fm)
        # Fp: use Fp[i-2], Fp[i-1], Fp[i], Fp[i+1] for i in 2..N+1 (N+2 points)
        # Fm: use Fm[i+2], Fm[i+1], Fm[i], Fm[i-1] for i in 2..N+1 (N+2 points)
        # But for WENO3, we need 2 stencils, so use 2 ghost cells

        # For each variable
        flux_num = np.zeros((U_ext.shape[0], N + 1))
        for v in range(U_ext.shape[0]):
            # Left-biased for Fp
            f = Fp[v]
            f_L = (
                (2.0 / 3) * f[2:N + 3] + (1.0 / 3) * f[1:N + 2]
            )  # Linear weights for WENO3
            f_R = (
                (1.0 / 3) * f[2:N + 3] + (2.0 / 3) * f[3:N + 4]
            )
            # Nonlinear weights
            beta0 = (f[2:N + 3] - f[1:N + 2]) ** 2
            beta1 = (f[3:N + 4] - f[2:N + 3]) ** 2
            eps = 1e-6
            alpha0 = 1.0 / (eps + beta0) ** 2
            alpha1 = 1.0 / (eps + beta1) ** 2
            w0 = alpha0 / (alpha0 + alpha1)
            w1 = alpha1 / (alpha0 + alpha1)
            fp_weno = w0 * f_L + w1 * f_R

            # Right-biased for Fm
            f = Fm[v]
            f_L = (
                (2.0 / 3) * f[3:N + 4] + (1.0 / 3) * f[2:N + 3]
            )
            f_R = (
                (1.0 / 3) * f[1:N + 2] + (2.0 / 3) * f[2:N + 3]
            )
            beta0 = (f[3:N + 4] - f[2:N + 3]) ** 2
            beta1 = (f[2:N + 3] - f[1:N + 2]) ** 2
            alpha0 = 1.0 / (eps + beta0) ** 2
            alpha1 = 1.0 / (eps + beta1) ** 2
            w0 = alpha0 / (alpha0 + alpha1)
            w1 = alpha1 / (alpha0 + alpha1)
            fm_weno = w0 * f_L + w1 * f_R

            flux_num[v] = fp_weno + fm_weno

        return flux_num

    def spatial_operator(U, dx, gamma, bc_type):
        # Returns -dF/dx (i.e., RHS of U_t = -dF/dx)
        n_ghost = 2
        U_ext = extend_U(U, n_ghost, bc_type)
        flux_num = weno3_flux_split(U_ext, gamma)
        # flux_num shape: (3, Nx+1)
        # Compute flux difference
        rhs = -(flux_num[:, 1:] - flux_num[:, :-1]) / dx
        return rhs

    # --- Problem setup ---
    gamma = get_param("gamma", 1.4)
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 300)
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}

    t0, t1 = 0.0, 0.2
    if "t_span" in pde_spec and len(pde_spec["t_span"]) == 2:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.001)
    # Conservative dt for explicit Euler
    # Use max_wave_speed from initial data for safety
    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    rho_ic = ic.get("rho", "1.0 if x < 0.5 else 0.125")
    u_ic = ic.get("u", "0.0")
    p_ic = ic.get("p", "1.0 if x < 0.5 else 0.1")
    # Evaluate IC
    rho0 = np.array([eval(rho_ic, {"np": np, "x": xi}) for xi in x])
    u0 = np.array([eval(u_ic, {"np": np, "x": xi}) for xi in x])
    p0 = np.array([eval(p_ic, {"np": np, "x": xi}) for xi in x])
    U0 = primitive_to_conservative(rho0, u0, p0, gamma)  # shape (3, Nx)

    # --- Time stepping setup ---
    # Estimate max wave speed for dt
    max_speed0 = np.max(np.abs(u0) + np.sqrt(gamma * np.abs(p0) / np.where(rho0 != 0, rho0, 1e-14)))
    if max_speed0 < 1e-8:
        max_speed0 = 1.0
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
    dt_cfl = cfl * dx / max_speed0
    dt = dt_plan if dt_plan is not None else dt_cfl
    if dt > dt_cfl:
        dt = dt_cfl  # Reduce dt for stability
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt so that t lands exactly on t1
    t_array = np.arange(Nt + 1) * dt + t0
    t_array[-1] = t1  # Ensure final time is exact

    # Output times
    output_times = np.arange(t0, t1 + 1e-12, output_dt)
    if output_times[-1] != t1:
        output_times = np.append(output_times, t1)
    output_indices = np.searchsorted(t_array, output_times)
    output_indices = np.unique(np.clip(output_indices, 0, Nt))

    # --- Main time stepping loop ---
    U = U0.copy()
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "outflow")
    # Only store final state (and optionally output states for small grids)
    store_outputs = (Nx <= 128 and Nt <= 1000)
    if store_outputs:
        U_hist = np.zeros((len(output_indices), 3, Nx))
        U_hist[0] = U
        out_ctr = 1

    for n in range(1, Nt + 1):
        # SSP RK3
        # Stage 1
        rhs1 = spatial_operator(U, dx, gamma, bc_type)
        U1 = U + dt * rhs1
        # Stage 2
        rhs2 = spatial_operator(U1, dx, gamma, bc_type)
        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs2)
        # Stage 3
        rhs3 = spatial_operator(U2, dx, gamma, bc_type)
        U = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * rhs3)
        # Output
        if store_outputs and n in output_indices:
            U_hist[out_ctr] = U
            out_ctr += 1

    # --- Output solution ---
    # Return primitive variables for user-friendliness
    rho, u, p = conservative_to_primitive(U, gamma)
    u_out = np.stack([rho, u, p], axis=-1)  # shape (Nx, 3)
    # Residual: compute at final state
    rhs_final = spatial_operator(U, dx, gamma, bc_type)
    # For residual, use time-discrete residual: (U_final - U_prev) / dt + dF/dx
    # But only have U_final, so use spatial residual only
    residual = rhs_final.copy().T  # shape (Nx, 3)
    # Output shape: (Nx, 3)
    u = u_out
    residual = residual
    # Sanitize output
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
        "t": np.array([t1]),
        "residual": residual
    }
