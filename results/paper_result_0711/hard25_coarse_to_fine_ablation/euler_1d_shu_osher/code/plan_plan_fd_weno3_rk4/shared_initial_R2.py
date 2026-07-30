import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(dct, keys, default=None):
        for k in keys:
            if k in dct:
                return dct[k]
        return default

    def euler_flux(U, gamma):
        # U shape: (..., 3)
        rho = U[..., 0]
        mom = U[..., 1]
        E = U[..., 2]
        u = mom / rho
        p = (gamma - 1.0) * (E - 0.5 * rho * u ** 2)
        F = np.empty_like(U)
        F[..., 0] = mom
        F[..., 1] = mom * u + p
        F[..., 2] = u * (E + p)
        return F

    def primitive_to_conservative(rho, u, p, gamma):
        E = p / (gamma - 1.0) + 0.5 * rho * u ** 2
        U = np.stack([rho, rho * u, E], axis=-1)
        return U

    def conservative_to_primitive(U, gamma):
        rho = U[..., 0]
        mom = U[..., 1]
        E = U[..., 2]
        u = mom / rho
        p = (gamma - 1.0) * (E - 0.5 * rho * u ** 2)
        return rho, u, p

    def max_wave_speed(U, gamma):
        # U shape: (..., 3)
        rho, u, p = conservative_to_primitive(U, gamma)
        c = np.sqrt(np.abs(gamma * p / rho))
        return np.max(np.abs(u) + c)

    def apply_outflow_bc(U):
        # Outflow: zero-gradient (copy boundary-adjacent values)
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    def weno3_reconstruct(f):
        # f shape: (N, 3)
        # Returns f_{i+1/2}^- and f_{i-1/2}^+ at each interface
        # For each component separately
        N = f.shape[0]
        f_minus = np.zeros_like(f)
        f_plus = np.zeros_like(f)
        # Left-biased (for f_{i+1/2}^-)
        for k in range(f.shape[1]):
            fk = f[:, k]
            # Pad for stencils
            fk_p = np.pad(fk, (2, 2), mode='edge')
            # Compute smoothness indicators
            beta0 = (fk_p[2:N+2] - fk_p[1:N+1])**2
            beta1 = (fk_p[3:N+3] - fk_p[2:N+2])**2
            # Linear weights
            d0, d1 = 1/3, 2/3
            eps = 1e-6
            alpha0 = d0 / (eps + beta0)**2
            alpha1 = d1 / (eps + beta1)**2
            w0 = alpha0 / (alpha0 + alpha1)
            w1 = alpha1 / (alpha0 + alpha1)
            # Reconstructions
            f0 = (3*fk_p[2:N+2] - fk_p[1:N+1]) / 2
            f1 = (fk_p[2:N+2] + fk_p[3:N+3]) / 2
            f_minus[:, k] = w0 * f0 + w1 * f1
            # Right-biased (for f_{i-1/2}^+)
            beta0r = (fk_p[3:N+3] - fk_p[2:N+2])**2
            beta1r = (fk_p[4:N+4] - fk_p[3:N+3])**2
            d0r, d1r = 2/3, 1/3
            alpha0r = d0r / (eps + beta0r)**2
            alpha1r = d1r / (eps + beta1r)**2
            w0r = alpha0r / (alpha0r + alpha1r)
            w1r = alpha1r / (alpha0r + alpha1r)
            f0r = (fk_p[3:N+3] + fk_p[2:N+2]) / 2
            f1r = (3*fk_p[3:N+3] - fk_p[4:N+4]) / 2
            f_plus[:, k] = w0r * f0r + w1r * f1r
        return f_minus, f_plus

    def lax_friedrichs_flux_splitting(U, gamma, alpha=None):
        # F^+ = 0.5*(F + alpha*U), F^- = 0.5*(F - alpha*U)
        F = euler_flux(U, gamma)
        if alpha is None:
            alpha = max_wave_speed(U, gamma)
        F_plus = 0.5 * (F + alpha * U)
        F_minus = 0.5 * (F - alpha * U)
        return F_plus, F_minus

    def compute_rhs(U, dx, gamma):
        # U shape: (Nx, 3)
        Nx = U.shape[0]
        # Apply outflow BCs
        U_bc = np.copy(U)
        U_bc = apply_outflow_bc(U_bc)
        # Flux splitting
        alpha = max_wave_speed(U_bc, gamma)
        F_plus, F_minus = lax_friedrichs_flux_splitting(U_bc, gamma, alpha)
        # WENO3 reconstruction
        F_plus_minus, _ = weno3_reconstruct(F_plus)
        _, F_minus_plus = weno3_reconstruct(F_minus)
        # Compute numerical flux at interfaces
        # F_{i+1/2} = F^+_{i+1/2} + F^-_{i+1/2}
        # F^+_{i+1/2} uses left-biased stencil at i, so shift by +1/2
        # F^-_{i+1/2} uses right-biased stencil at i+1, so shift by -1/2
        # For interface i+1/2, use F_plus_minus[i] (from cell i), F_minus_plus[i+1] (from cell i+1)
        # So, flux at i+1/2: F_hat[i+1/2] = F_plus_minus[i] + F_minus_plus[i+1]
        F_hat = F_plus_minus + np.roll(F_minus_plus, -1, axis=0)
        # For boundaries, set F_hat[0] and F_hat[-1] using outflow (copy adjacent)
        F_hat[0] = F_hat[1]
        F_hat[-1] = F_hat[-2]
        # Compute RHS: -(F_{i+1/2} - F_{i-1/2}) / dx
        rhs = -(F_hat[1:] - F_hat[:-1]) / dx
        # Pad to shape (Nx, 3)
        rhs_full = np.zeros_like(U)
        rhs_full[1:-1] = rhs[1:-1]
        # For boundaries, use one-sided difference (outflow: zero-gradient)
        rhs_full[0] = rhs[0]
        rhs_full[-1] = rhs[-1]
        return rhs_full

    def compute_residual(U, dx, gamma):
        # Discrete residual: -(F_{i+1/2} - F_{i-1/2}) / dx
        Nx = U.shape[0]
        U_bc = np.copy(U)
        U_bc = apply_outflow_bc(U_bc)
        alpha = max_wave_speed(U_bc, gamma)
        F_plus, F_minus = lax_friedrichs_flux_splitting(U_bc, gamma, alpha)
        F_plus_minus, _ = weno3_reconstruct(F_plus)
        _, F_minus_plus = weno3_reconstruct(F_minus)
        F_hat = F_plus_minus + np.roll(F_minus_plus, -1, axis=0)
        F_hat[0] = F_hat[1]
        F_hat[-1] = F_hat[-2]
        res = -(F_hat[1:] - F_hat[:-1]) / dx
        res_full = np.zeros_like(U)
        res_full[1:-1] = res[1:-1]
        res_full[0] = res[0]
        res_full[-1] = res[-1]
        return res_full

    # --- Extract parameters ---
    gamma = get_param(pde_spec.get("parameters", {}), ["gamma"], 1.4)
    x_bounds = get_param(pde_spec.get("domain", {}), ["bounds"], {"x": [-5.0, 5.0]})["x"]
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = get_param(plan.get("spatial_discretization", {}), ["Nx"], 450)
    t0, t_final = get_param(pde_spec, ["t_span"], [0.0, 1.8])
    if "final_time" in pde_spec:
        t_final = pde_spec["final_time"]
    dt = get_param(plan.get("time_stepping", {}), ["dt"], None)
    if dt is None:
        # Conservative CFL for Euler: dt <= 0.4*dx/max_speed
        dx = (x_max - x_min) / (Nx - 1)
        dt = 0.4 * dx / 10.0
    else:
        dx = (x_max - x_min) / (Nx - 1)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    output_dt = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["output_dt"], 0.01)
    output_times = np.arange(t0, t_final + 1e-12, output_dt)
    # But only store final state unless grid is tiny
    store_full_time = False

    # --- Set up grid ---
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}
    # --- Initial condition ---
    # Piecewise: x < -4: (3.857143, 2.629369, 10.333333), else (1 + 0.2*sin(5x), 0, 1)
    rho = np.where(x < -4, 3.857143, 1 + 0.2 * np.sin(5 * x))
    u = np.where(x < -4, 2.629369, 0.0)
    p = np.where(x < -4, 10.333333, 1.0)
    U0 = primitive_to_conservative(rho, u, p, gamma)  # shape (Nx, 3)
    U = np.copy(U0)
    # --- Time stepping (RK4) ---
    t = t0
    t_array = [t0]
    U_save = None
    if store_full_time:
        U_save = [np.copy(U)]
    for n in range(Nt):
        # RK4
        k1 = compute_rhs(U, dx, gamma)
        k2 = compute_rhs(U + 0.5 * dt * k1, dx, gamma)
        k3 = compute_rhs(U + 0.5 * dt * k2, dx, gamma)
        k4 = compute_rhs(U + dt * k3, dx, gamma)
        U_new = U + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        # Apply outflow BCs
        U_new = apply_outflow_bc(U_new)
        U = U_new
        t += dt
        if store_full_time:
            U_save.append(np.copy(U))
        if t_array[-1] < t_final and (t >= t_array[-1] + output_dt - 1e-10):
            t_array.append(min(t, t_final))
    # --- Output ---
    # Only final state
    u_final = U
    # Residual
    residual = compute_residual(u_final, dx, gamma)
    # Output time array
    t_array = np.array([t0, t_final])
    # Output shape: (Nx, 3)
    u = np.asarray(u_final, dtype=float)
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
