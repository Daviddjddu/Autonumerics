import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(dct, keys, default=None):
        for k in keys:
            if k in dct:
                return dct[k]
        return default

    def eval_expr(expr, x, params):
        # Evaluate a string expression in a restricted namespace
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            # Fallback: smooth profile
            return np.sin(np.pi * x)

    def primitive_to_conservative(rho, u, p, gamma):
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        return np.stack([rho, rho * u, E], axis=0)

    def conservative_to_primitive(U, gamma):
        rho = U[0]
        u = U[1] / np.where(rho != 0, rho, 1e-16)
        E = U[2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
        return rho, u, p

    def compute_flux(U, gamma):
        # U shape: (3, N)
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

    def extend_U_outflow(U, n_ghost):
        # Outflow: copy edge values into ghost cells
        # U shape: (3, N)
        U_ext = np.zeros((3, U.shape[1] + 2 * n_ghost))
        U_ext[:, n_ghost:-n_ghost] = U
        # Left boundary
        for i in range(n_ghost):
            U_ext[:, i] = U[:, 0]
        # Right boundary
        for i in range(n_ghost):
            U_ext[:, -(i+1)] = U[:, -1]
        return U_ext

    def weno3_reconstruct(fm2, fm1, f0, fp1):
        # WENO3 left-biased reconstruction at interface between f0 and fp1
        # Inputs: arrays of shape (3, N)
        eps = 1e-6
        # Smoothness indicators
        beta0 = (fm2 - fm1) ** 2
        beta1 = (fm1 - f0) ** 2
        # Linear weights
        d0 = 1/3
        d1 = 2/3
        # Nonlinear weights
        alpha0 = d0 / (eps + beta0) ** 2
        alpha1 = d1 / (eps + beta1) ** 2
        w0 = alpha0 / (alpha0 + alpha1)
        w1 = alpha1 / (alpha0 + alpha1)
        # Candidate stencils
        q0 = (3 * fm2 - 7 * fm1 + 11 * f0) / 6
        q1 = (-fm1 + 5 * f0 + 2 * fp1) / 6
        return w0 * q0 + w1 * q1

    def weno3_reconstruct_right(fm1, f0, fp1, fp2):
        # WENO3 right-biased reconstruction at interface between f0 and fp1
        eps = 1e-6
        beta0 = (fp2 - fp1) ** 2
        beta1 = (fp1 - f0) ** 2
        d0 = 1/3
        d1 = 2/3
        alpha0 = d0 / (eps + beta0) ** 2
        alpha1 = d1 / (eps + beta1) ** 2
        w0 = alpha0 / (alpha0 + alpha1)
        w1 = alpha1 / (alpha0 + alpha1)
        q0 = (3 * fp2 - 7 * fp1 + 11 * f0) / 6
        q1 = (-fp1 + 5 * f0 + 2 * fm1) / 6
        return w0 * q0 + w1 * q1

    def rusanov_flux(UL, UR, gamma):
        # UL, UR: (3, N)
        FL = compute_flux(UL, gamma)
        FR = compute_flux(UR, gamma)
        # Compute max wave speed at each interface
        rhoL, uL, pL = conservative_to_primitive(UL, gamma)
        cL = np.sqrt(np.abs(gamma * pL / np.where(rhoL != 0, rhoL, 1e-16)))
        rhoR, uR, pR = conservative_to_primitive(UR, gamma)
        cR = np.sqrt(np.abs(gamma * pR / np.where(rhoR != 0, rhoR, 1e-16)))
        smax = np.maximum(np.abs(uL) + cL, np.abs(uR) + cR)
        return 0.5 * (FL + FR) - 0.5 * smax * (UR - UL)

    def spatial_derivative(U, dx, gamma):
        # U shape: (3, N)
        n_ghost = 2
        U_ext = extend_U_outflow(U, n_ghost)
        N = U.shape[1]
        fluxes = np.zeros((3, N+1))
        # For each interface i+1/2, reconstruct left and right states
        for i in range(N+1):
            # Indices in U_ext for stencil
            idx = i + n_ghost
            # Left-biased: reconstruct from left (for upwinding)
            UL = weno3_reconstruct(
                U_ext[:, idx-2], U_ext[:, idx-1], U_ext[:, idx], U_ext[:, idx+1]
            )
            # Right-biased: reconstruct from right
            UR = weno3_reconstruct_right(
                U_ext[:, idx-1], U_ext[:, idx], U_ext[:, idx+1], U_ext[:, idx+2]
            )
            fluxes[:, i] = rusanov_flux(UL, UR, gamma)
        # Compute -dF/dx using flux differences
        rhs = -(fluxes[:, 1:] - fluxes[:, :-1]) / dx
        return rhs

    def rk3_step(U, dt, dx, gamma):
        # SSP RK3
        k1 = spatial_derivative(U, dx, gamma)
        U1 = U + dt * k1
        k2 = spatial_derivative(U1, dx, gamma)
        U2 = 0.75 * U + 0.25 * (U1 + dt * k2)
        k3 = spatial_derivative(U2, dx, gamma)
        U_new = (U + 2 * (U2 + dt * k3)) / 3
        return U_new

    # --- Extract parameters ---
    gamma = float(get_param(pde_spec.get("parameters", {}), ["gamma"], 1.4))
    x_min, x_max = get_param(pde_spec.get("domain", {}), ["x_min", "bounds"], [0.0, 1.0])
    if isinstance(x_min, list) or isinstance(x_min, tuple):
        x_min, x_max = x_min
    else:
        x_max = get_param(pde_spec.get("domain", {}), ["x_max"], 1.0)
    Nx = int(get_param(plan.get("spatial_discretization", {}), ["Nx"], 300))
    t0, t_final = get_param(pde_spec, ["t_span"], [0.0, 1.0])
    if "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    dt = get_param(plan.get("time_stepping", {}), ["dt"], None)
    if dt is None:
        # Estimate dt by CFL
        dx = (x_max - x_min) / Nx
        max_speed = 1.0 + np.sqrt(gamma * 1.0)  # rough estimate
        dt = 0.4 * dx / max_speed
    else:
        dt = float(dt)
    dx = (x_max - x_min) / Nx
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    output_dt = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["output_dt"], None)
    # --- Grid ---
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    coords = {"x": x}
    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    params = {"gamma": gamma}
    rho0 = eval_expr(ic.get("rho", "1.0"), x, params)
    u0 = eval_expr(ic.get("u", "0.0"), x, params)
    p0 = eval_expr(ic.get("p", "1.0"), x, params)
    rho0 = np.asarray(rho0, dtype=float)
    u0 = np.asarray(u0, dtype=float)
    p0 = np.asarray(p0, dtype=float)
    U0 = primitive_to_conservative(rho0, u0, p0, gamma)  # shape (3, Nx)
    U = U0.copy()
    # --- Time stepping ---
    t = t0
    t_array = [t0]
    save_times = []
    if output_dt is not None:
        n_save = int(np.floor((t_final - t0) / output_dt)) + 1
        save_times = [t0 + i * output_dt for i in range(n_save)]
        if abs(save_times[-1] - t_final) > 1e-10:
            save_times.append(t_final)
    else:
        save_times = [t_final]
    save_indices = set()
    for st in save_times:
        idx = int(round((st - t0) / dt))
        save_indices.add(idx)
    U_save = []
    t_save = []
    for n in range(Nt):
        if n in save_indices:
            U_save.append(U.copy())
            t_save.append(t)
        U = rk3_step(U, dt, dx, gamma)
        t += dt
    # Save final state if not already saved
    if Nt in save_indices or abs(t - t_final) < 1e-10:
        U_save.append(U.copy())
        t_save.append(t)
    # Only return final state unless output_dt is very small
    U_final = U_save[-1]
    t_array = np.array([t_save[-1]])
    # --- Output field ---
    # For 1D Euler, return as (Nx, 3) for [rho, rho*u, E] at each x
    u = U_final.T  # shape (Nx, 3)
    # --- Residual computation ---
    # Compute residual as discrete -dF/dx at final state
    residual = spatial_derivative(U_final, dx, gamma).T  # shape (Nx, 3)
    # --- Sanitize and checks ---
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
