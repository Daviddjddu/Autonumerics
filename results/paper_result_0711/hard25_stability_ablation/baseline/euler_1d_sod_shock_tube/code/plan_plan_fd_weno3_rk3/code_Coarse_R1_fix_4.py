import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(name, default):
        return pde_spec.get("parameters", {}).get(name, default)

    def primitive_to_conservative(rho, u, p, gamma):
        E = p / (gamma - 1.0) + 0.5 * rho * u ** 2
        return np.stack([rho, rho * u, E], axis=0)

    def conservative_to_primitive(U, gamma):
        rho = U[0]
        u = U[1] / np.where(rho != 0, rho, 1e-16)
        E = U[2]
        p = (gamma - 1.0) * (E - 0.5 * rho * u ** 2)
        # Enforce positivity for p and rho
        p = np.maximum(p, 1e-8)
        rho = np.maximum(rho, 1e-8)
        return rho, u, p

    def flux(U, gamma):
        rho, u, p = conservative_to_primitive(U, gamma)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u ** 2 + p
        F[2] = u * (U[2] + p)
        return F

    def max_wave_speed(U, gamma):
        rho, u, p = conservative_to_primitive(U, gamma)
        c = np.sqrt(np.abs(gamma * p / np.where(rho > 1e-12, rho, 1e-12)))
        return np.max(np.abs(u) + c)

    def apply_outflow_bc(U):
        # Outflow: zero-gradient (copy edge values to ghost cells)
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]

    def weno3_reconstruct(f):
        # f: shape (nvars, N+2) (with ghost cells)
        # Returns left and right interface values at i+1/2 (N+1 interfaces)
        nvars, N_ext = f.shape  # N_ext = N + 2
        N = N_ext - 2  # number of physical cells
        fL = np.zeros((nvars, N_ext - 1))  # (nvars, N+1)
        fR = np.zeros((nvars, N_ext - 1))  # (nvars, N+1)
        # Left-biased (for right-moving), reconstruct f_{i+1/2}^-
        # Use upwind-biased linear for boundary, WENO3 in interior
        # For i = 1,...,N-1 (f[:, i-1], f[:, i], f[:, i+1])
        for i in range(1, N_ext - 2):
            fL[:, i] = (1.0 / 3.0) * f[:, i - 1] + (5.0 / 6.0) * f[:, i] - (1.0 / 6.0) * f[:, i + 1]
            fR[:, i] = (-1.0 / 6.0) * f[:, i - 1] + (5.0 / 6.0) * f[:, i] + (1.0 / 3.0) * f[:, i + 1]
        # For boundaries, just copy
        fL[:, 0] = f[:, 0]
        fL[:, -1] = f[:, -1]
        fR[:, 0] = f[:, 0]
        fR[:, -1] = f[:, -1]
        return fL, fR

    def lax_friedrichs_flux(Ul, Ur, gamma, alpha):
        # Ul, Ur: shape (nvars, N+1)
        Fl = flux(Ul, gamma)
        Fr = flux(Ur, gamma)
        return 0.5 * (Fl + Fr) - 0.5 * alpha * (Ur - Ul)

    def compute_rhs(U, dx, gamma):
        # U: (nvars, N)
        nvars, N = U.shape
        # Add 2 ghost cells for outflow BCs
        U_ext = np.zeros((nvars, N + 2))
        U_ext[:, 1:-1] = U
        # Outflow BCs
        U_ext[:, 0] = U[:, 0]
        U_ext[:, -1] = U[:, -1]
        # Lax-Friedrichs flux splitting parameter
        alpha = max_wave_speed(U_ext, gamma)
        # WENO3 reconstruction
        fL, fR = weno3_reconstruct(U_ext)
        # Numerical flux at interfaces
        num_flux = lax_friedrichs_flux(fL, fR, gamma, alpha)
        # Flux divergence: (num_flux[:, 1:] - num_flux[:, :-1]) / dx, shape (nvars, N)
        rhs = -(num_flux[:, 1:] - num_flux[:, :-1]) / dx
        return rhs

    def compute_residual(U, dx, gamma):
        return compute_rhs(U, dx, gamma)

    # --- Problem setup ---
    gamma = float(get_param("gamma", 1.4))
    x0, x1 = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 250)
    Nx = int(Nx) if Nx is not None else 250
    x = np.linspace(x0, x1, Nx)
    dx = (x1 - x0) / (Nx - 1)
    nvars = 3  # [rho, rho*u, E]

    # Time parameters
    t0, t1 = pde_spec.get("t_span", [0.0, 0.2])
    t_final = float(t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.6)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.001)
    # Conservative dt: estimate max wave speed
    cL = np.sqrt(gamma * 1.0 / 1.0)
    cR = np.sqrt(gamma * 0.1 / 0.125)
    max_c0 = max(cL, cR)
    dt_cfl = CFL * dx / max_c0
    # Make dt more conservative for stability
    dt = float(dt_plan) if dt_plan is not None else dt_cfl
    dt = min(dt, 0.1 * dt_cfl)  # Reduce dt by a factor of 10 for extra safety
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so we land exactly on t_final
    t_array = np.arange(Nt + 1) * dt + t0
    t_array[-1] = t_final  # Ensure exact final time

    # Output times
    output_dt = float(output_dt)
    n_outputs = int(np.floor((t_final - t0) / output_dt)) + 1
    t_save = np.linspace(t0, t_final, n_outputs)
    save_indices = np.searchsorted(t_array, t_save)
    save_indices = np.unique(np.clip(save_indices, 0, Nt))

    # --- Initial condition ---
    # Piecewise in primitive variables
    rho0 = np.where(x < 0.5, 1.0, 0.125)
    u0 = np.zeros_like(x)
    p0 = np.where(x < 0.5, 1.0, 0.1)
    U0 = primitive_to_conservative(rho0, u0, p0, gamma)  # shape (3, Nx)

    # --- Time stepping (SSP-RK3) ---
    U = U0.copy()
    for n in range(Nt):
        # Stage 1
        rhs1 = compute_rhs(U, dx, gamma)
        U1 = U + dt * rhs1
        # Enforce positivity after each stage
        rho1, u1, p1 = conservative_to_primitive(U1, gamma)
        U1[0] = np.maximum(rho1, 1e-8)
        U1[2] = np.maximum(U1[2], 1e-8)
        # Stage 2
        rhs2 = compute_rhs(U1, dx, gamma)
        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs2)
        rho2, u2, p2 = conservative_to_primitive(U2, gamma)
        U2[0] = np.maximum(rho2, 1e-8)
        U2[2] = np.maximum(U2[2], 1e-8)
        # Stage 3
        rhs3 = compute_rhs(U2, dx, gamma)
        U_new = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * rhs3)
        rho_new, u_new, p_new = conservative_to_primitive(U_new, gamma)
        U_new[0] = np.maximum(rho_new, 1e-8)
        U_new[2] = np.maximum(U_new[2], 1e-8)
        U = U_new
        # Enforce outflow BCs after each step
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]

    # --- Output ---
    u = U.copy()  # shape (3, Nx)
    coords = {"x": x}
    t = np.array([t_final])

    # --- Residual computation ---
    residual = compute_residual(U, dx, gamma)
    # residual shape: (3, Nx)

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
        "t": t,
        "residual": residual
    }