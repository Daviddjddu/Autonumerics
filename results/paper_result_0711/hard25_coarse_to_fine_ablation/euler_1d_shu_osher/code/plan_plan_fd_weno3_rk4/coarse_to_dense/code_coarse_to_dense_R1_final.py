import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Parameters and grid ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_min, x_max = pde_spec["domain"].get("x_min", -5.0), pde_spec["domain"].get("x_max", 5.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 450)
    if Nx is None:
        Nx = 450
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}

    # --- Time parameters ---
    t0, t1 = 0.0, 1.8
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)

    # --- Initial condition ---
    def initial_condition(x):
        rho = np.where(x < -4, 3.857143, 1 + 0.2 * np.sin(5 * x))
        u = np.where(x < -4, 2.629369, 0.0)
        p = np.where(x < -4, 10.333333, 1.0)
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        U = np.zeros((3, x.size))
        U[0] = rho
        U[1] = rho * u
        U[2] = E
        return U

    U = initial_condition(x)  # shape (3, Nx)

    # --- Helper functions for Euler fluxes ---
    def cons_to_prim(U):
        rho = U[0]
        u = np.zeros_like(rho)
        mask = rho > 1e-12
        u[mask] = U[1][mask] / rho[mask]
        E = U[2]
        p = np.zeros_like(rho)
        p[mask] = (gamma - 1) * (E[mask] - 0.5 * rho[mask] * u[mask] ** 2)
        # For any negative/zero density, set u, p to zero (should not happen)
        u[~mask] = 0.0
        p[~mask] = 0.0
        return rho, u, p

    def prim_to_cons(rho, u, p):
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        U = np.zeros((3, rho.size))
        U[0] = rho
        U[1] = rho * u
        U[2] = E
        return U

    def flux(U):
        rho, u, p = cons_to_prim(U)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u ** 2 + p
        F[2] = u * (U[2] + p)
        return F

    def max_wave_speed(U):
        rho, u, p = cons_to_prim(U)
        # Avoid division by zero or negative values
        c = np.zeros_like(rho)
        mask = (rho > 1e-12) & (p > 0)
        c[mask] = np.sqrt(gamma * p[mask] / rho[mask])
        return np.max(np.abs(u) + c)

    # --- Lax-Friedrichs flux splitting ---
    def lax_friedrichs_flux_split(U):
        F = flux(U)
        a = max_wave_speed(U)
        F_plus = 0.5 * (F + a * U)
        F_minus = 0.5 * (F - a * U)
        return F_plus, F_minus, a

    # --- WENO3 reconstruction (componentwise, robust) ---
    def weno3_reconstruct(f):
        # f: shape (3, N)
        N = f.shape[1]
        fp = np.zeros_like(f)
        fm = np.zeros_like(f)
        eps = 1e-6
        for k in range(3):
            # Left-biased (for F^+): reconstruct at i-1/2 (fp)
            # For i=2..N-1
            f0 = f[k, :-2]
            f1 = f[k, 1:-1]
            f2 = f[k, 2:]
            beta0 = (f0 - f1) ** 2
            beta1 = (f1 - f2) ** 2
            alpha0 = 1.0 / (eps + beta0) ** 2
            alpha1 = 1.0 / (eps + beta1) ** 2
            w0 = alpha0 / (alpha0 + alpha1)
            w1 = alpha1 / (alpha0 + alpha1)
            q0 = (3 * f0 + f1) / 4
            q1 = (f1 + 3 * f2) / 4
            fp[k, 2:] = w0 * q0 + w1 * q1
            fp[k, :2] = f[k, :2]
            # Right-biased (for F^-): reconstruct at i+1/2 (fm)
            f0m = f[k, 2:]
            f1m = f[k, 1:-1]
            f2m = f[k, :-2]
            beta0m = (f0m - f1m) ** 2
            beta1m = (f1m - f2m) ** 2
            alpha0m = 1.0 / (eps + beta0m) ** 2
            alpha1m = 1.0 / (eps + beta1m) ** 2
            w0m = alpha0m / (alpha0m + alpha1m)
            w1m = alpha1m / (alpha0m + alpha1m)
            q0m = (3 * f0m + f1m) / 4
            q1m = (f1m + 3 * f2m) / 4
            fm[k, :-2] = w0m * q0m + w1m * q1m
            fm[k, -2:] = f[k, -2:]
        return fp, fm

    # --- Compute RHS ---
    def compute_rhs(U):
        F_plus, F_minus, a = lax_friedrichs_flux_split(U)
        FpL, _ = weno3_reconstruct(F_plus)
        _, FmR = weno3_reconstruct(F_minus)
        # Numerical flux at i+1/2
        num_flux = FpL[:, 1:] + FmR[:, 1:]
        rhs = np.zeros_like(U)
        rhs[:, 1:-1] = -(num_flux[:, 1:] - num_flux[:, :-1]) / dx
        # Outflow BC: zero-gradient (copy adjacent)
        rhs[:, 0] = 0.0
        rhs[:, -1] = 0.0
        return rhs

    # --- Time stepping: RK4 with robust CFL check ---
    # Estimate initial max wave speed
    max_speed0 = max_wave_speed(U)
    dt_cfl = CFL * dx / (max_speed0 + 1e-8)
    dt = dt_plan if dt_plan is not None else dt_cfl
    # Reduce dt for robustness if necessary
    dt = min(dt, 0.5 * dt_cfl)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t = t0
    U_curr = U.copy()

    def apply_outflow(U):
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
        return U

    for n in range(Nt):
        # Recompute max wave speed for adaptive CFL safety
        max_speed = max_wave_speed(U_curr)
        dt_local = min(dt, CFL * dx / (max_speed + 1e-8), 0.5 * dt_cfl)
        # If dt_local is much smaller than dt, reduce dt for this step
        if dt_local < 0.5 * dt:
            dt = dt_local
        # RK4 steps
        k1 = compute_rhs(U_curr)
        U1 = apply_outflow(U_curr + 0.5 * dt * k1)
        k2 = compute_rhs(U1)
        U2 = apply_outflow(U_curr + 0.5 * dt * k2)
        k3 = compute_rhs(U2)
        U3 = apply_outflow(U_curr + dt * k3)
        k4 = compute_rhs(U3)
        U_next = U_curr + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        U_next = apply_outflow(U_next)
        # Prevent negative densities/pressures
        rho, u_, p_ = cons_to_prim(U_next)
        rho = np.maximum(rho, 1e-8)
        p_ = np.maximum(p_, 1e-8)
        U_next = prim_to_cons(rho, u_, p_)
        U_curr = U_next
        t += dt
        if t >= t1 - 1e-10:
            break

    # Final state
    U_final = U_curr.copy()
    rho, u, p = cons_to_prim(U_final)
    u_out = np.stack([rho, u, p], axis=-1)  # shape (Nx, 3)

    # --- Residual: discrete PDE residual at final state ---
    F = flux(U_final)
    F_face = 0.5 * (F[:, 1:] + F[:, :-1])
    resU = np.zeros_like(U_final)
    resU[:, 1:-1] = -(F_face[:, 1:] - F_face[:, :-1]) / dx
    residual = np.zeros_like(u_out)
    # Map to primitive residuals (approximate)
    residual[:, 0] = resU[0]
    residual[:, 1] = np.zeros_like(resU[1])
    mask_rho = U_final[0] > 1e-12
    residual[:, 1][mask_rho] = resU[1][mask_rho] / (U_final[0][mask_rho])
    residual[:, 2] = (gamma - 1) * (resU[2] - 0.5 * resU[0] * (u ** 2))

    # Sanitize output
    u = np.asarray(u_out, dtype=float)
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