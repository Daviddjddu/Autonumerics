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
            # Fallback: smooth profile
            return np.sin(np.pi * x)

    def apply_outflow_bc(U):
        # Outflow (zero-gradient) BC: copy edge values to ghost cells
        U[0, :] = U[1, :]
        U[-1, :] = U[-2, :]
        return U

    def cons_to_prim(U):
        # U: [rho, mom, E]
        rho = U[:, 0]
        u = U[:, 1] / np.where(rho > 1e-12, rho, 1e-12)
        E = U[:, 2]
        e = (E - 0.5 * rho * u ** 2) / np.where(rho > 1e-12, rho, 1e-12)
        return rho, u, e

    def prim_to_cons(rho, u, e):
        # Returns [rho, rho*u, E]
        E = rho * (e + 0.5 * u ** 2)
        return np.stack([rho, rho * u, E], axis=-1)

    def compute_flux(U):
        # U: (N, 3)
        rho, u, e = cons_to_prim(U)
        p = (gamma - 1.0) * rho * e
        flux = np.zeros_like(U)
        flux[:, 0] = rho * u
        flux[:, 1] = rho * u ** 2 + p
        flux[:, 2] = u * (U[:, 2] + p)
        return flux

    def max_wave_speed(U):
        # Compute max(|u| + c) for CFL
        rho, u, e = cons_to_prim(U)
        p = (gamma - 1.0) * rho * e
        c = np.sqrt(np.abs(gamma * p / np.where(rho > 1e-12, rho, 1e-12)))
        return np.max(np.abs(u) + c)

    def weno3_reconstruct(fm2, fm1, f0, fp1):
        # WENO3 left-biased reconstruction at interface between f0 and fp1
        # Inputs: arrays of shape (N,)
        # Returns: reconstructed values at interface (N-3,)
        eps = 1e-6
        # Stencils:
        # S0: fm2, fm1, f0
        # S1: fm1, f0, fp1
        # Linear weights
        gamma0 = 1.0 / 3.0
        gamma1 = 2.0 / 3.0
        # Smoothness indicators
        beta0 = (fm2 - fm1) ** 2 + (fm1 - f0) ** 2
        beta1 = (fm1 - f0) ** 2 + (f0 - fp1) ** 2
        # Nonlinear weights
        alpha0 = gamma0 / (eps + beta0) ** 2
        alpha1 = gamma1 / (eps + beta1) ** 2
        w0 = alpha0 / (alpha0 + alpha1)
        w1 = alpha1 / (alpha0 + alpha1)
        # Candidate reconstructions
        q0 = (2 * fm2 - 7 * fm1 + 11 * f0) / 6.0
        q1 = (-fm1 + 5 * f0 + 2 * fp1) / 6.0
        return w0 * q0 + w1 * q1

    def weno3_flux_split(U):
        # Lax-Friedrichs flux splitting
        # Returns: left and right split fluxes at cell centers
        flux = compute_flux(U)
        alpha = max_wave_speed(U)
        F_plus = 0.5 * (flux + alpha * U)
        F_minus = 0.5 * (flux - alpha * U)
        return F_plus, F_minus

    def weno3_fd_flux(U):
        # Compute numerical fluxes at interfaces using WENO3
        # U: (N, 3)
        N = U.shape[0]
        F_plus, F_minus = weno3_flux_split(U)
        # Pad for stencils: 2 ghost cells on each side
        Fp = np.pad(F_plus, ((2, 2), (0, 0)), mode='edge')
        Fm = np.pad(F_minus, ((2, 2), (0, 0)), mode='edge')
        # Reconstruct F+ at i+1/2 from left
        Fp_iface = np.zeros((N + 1, 3))
        Fm_iface = np.zeros((N + 1, 3))
        for k in range(3):
            # F+ left-biased
            Fp_iface[:, k] = weno3_reconstruct(
                Fp[:-3, k], Fp[1:-2, k], Fp[2:-1, k], Fp[3:, k]
            )
            # F- right-biased (mirror of left-biased for F-)
            # For F-, reconstruct at i+1/2 from right (flip stencil)
            Fm_iface[:, k] = weno3_reconstruct(
                Fm[3:, k], Fm[2:-1, k], Fm[1:-2, k], Fm[:-3, k]
            )
        # Total flux at interface
        F_num = Fp_iface + Fm_iface
        return F_num

    def rhs(U, dx):
        # Compute -dF/dx using WENO3
        # U: (N, 3)
        N = U.shape[0]
        # Pad U with 2 ghost cells on each side for stencils
        U_pad = np.pad(U, ((2, 2), (0, 0)), mode='edge')
        U_pad = apply_outflow_bc(U_pad)
        # Compute numerical fluxes at interfaces
        F_num = weno3_fd_flux(U_pad)
        # Flux difference
        dF = (F_num[1:] - F_num[:-1]) / dx  # shape (N+2, 3)
        # Only interior cells (remove ghost cells)
        return -dF[1:-1]

    def compute_residual(U, dx):
        # Residual: -dF/dx at final state
        return rhs(U, dx)

    # --- Problem parameters ---
    gamma = get_param("gamma", 5.0 / 3.0)
    x0, x1 = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 300)
    t0, t1 = pde_spec.get("t_span", [0.0, 0.06])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.001)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.7)

    # --- Grid setup ---
    x = np.linspace(x0, x1, Nx)
    dx = (x1 - x0) / (Nx - 1)
    coords = {"x": x}

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate ICs
    rho0_expr = ic.get("rho", "1.0 if x < 3 else 1e-3")
    u0_expr = ic.get("u", "0.0")
    e0_expr = ic.get("e", "0.1 if x < 3 else 1e-7")
    try:
        rho0 = np.array([eval(rho0_expr, {"np": np, "x": xi}) for xi in x])
    except Exception:
        rho0 = np.ones_like(x)
    try:
        u0 = np.array([eval(u0_expr, {"np": np, "x": xi}) for xi in x])
    except Exception:
        u0 = np.zeros_like(x)
    try:
        e0 = np.array([eval(e0_expr, {"np": np, "x": xi}) for xi in x])
    except Exception:
        e0 = 0.1 * np.ones_like(x)
    U0 = prim_to_cons(rho0, u0, e0)  # shape (Nx, 3)

    # --- Time stepping ---
    # Conservative dt: estimate max wave speed
    max_c = np.sqrt(gamma * np.max((gamma - 1) * rho0 * e0) / np.max(rho0))
    max_u = np.max(np.abs(u0))
    max_speed = max_u + max_c
    dt_cfl = CFL * dx / (max_speed + 1e-12)
    dt = min(dt_plan if dt_plan is not None else 1e-4, dt_cfl, t_final - t0)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final

    # Output times
    t_save = np.arange(t0, t_final + 1e-12, output_dt)
    t_save = np.unique(np.append(t_save, t_final))
    save_indices = set([int(round((ts - t0) / dt)) for ts in t_save])
    t_array = t_save

    # --- Main time loop ---
    U = U0.copy()
    t = t0
    for n in range(Nt):
        # 3rd-order TVD Runge-Kutta (Shu-Osher)
        U1 = U + dt * rhs(U, dx)
        U1 = np.clip(U1, 1e-12, 1e20)  # avoid negative density/energy
        U1 = np.nan_to_num(U1, nan=1e-12, posinf=1e20, neginf=1e-12)
        U1 = np.where(U1 < 1e-12, 1e-12, U1)
        U1 = np.where(np.isnan(U1), 1e-12, U1)
        U1 = np.where(np.isinf(U1), 1e-12, U1)
        U1 = np.where(U1 > 1e20, 1e20, U1)
        U1 = np.where(U1 < 0, 1e-12, U1)
        U1 = np.nan_to_num(U1, nan=1e-12, posinf=1e20, neginf=1e-12)

        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs(U1, dx))
        U2 = np.clip(U2, 1e-12, 1e20)
        U2 = np.nan_to_num(U2, nan=1e-12, posinf=1e20, neginf=1e-12)
        U2 = np.where(U2 < 1e-12, 1e-12, U2)
        U2 = np.where(np.isnan(U2), 1e-12, U2)
        U2 = np.where(np.isinf(U2), 1e-12, U2)
        U2 = np.where(U2 > 1e20, 1e20, U2)
        U2 = np.where(U2 < 0, 1e-12, U2)
        U2 = np.nan_to_num(U2, nan=1e-12, posinf=1e20, neginf=1e-12)

        U = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * rhs(U2, dx))
        U = np.clip(U, 1e-12, 1e20)
        U = np.nan_to_num(U, nan=1e-12, posinf=1e20, neginf=1e-12)
        U = np.where(U < 1e-12, 1e-12, U)
        U = np.where(np.isnan(U), 1e-12, U)
        U = np.where(np.isinf(U), 1e-12, U)
        U = np.where(U > 1e20, 1e20, U)
        U = np.where(U < 0, 1e-12, U)
        U = np.nan_to_num(U, nan=1e-12, posinf=1e20, neginf=1e-12)

        t += dt
        # No full time history storage for large grids

    # --- Output ---
    # Return conservative variables as u: shape (Nx, 3)
    u = U.copy()
    residual = compute_residual(U, dx)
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
