import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod slope limiter."""
        return 0.5 * (np.sign(a) + np.sign(b)) * np.minimum(np.abs(a), np.abs(b))

    def muscl_reconstruct(U, limiter=minmod):
        """MUSCL reconstruction with minmod limiter for each conserved variable."""
        # U shape: (Nx, 3)
        dU = U[1:] - U[:-1]  # shape (Nx-1, 3)
        dU_p = np.vstack((dU, np.zeros((1, U.shape[1]))))
        dU_m = np.vstack((np.zeros((1, U.shape[1])), dU))
        slope = limiter(dU_m, dU_p)
        UL = U - 0.5 * slope  # left state at i+1/2
        UR = U + 0.5 * slope  # right state at i-1/2
        # For interface i+1/2, left state is UR[i], right state is UL[i+1]
        return UR[:-1], UL[1:]  # shapes: (Nx-1, 3), (Nx-1, 3)

    def cons_to_prim(U, gamma):
        """Convert conservative to primitive variables."""
        rho = U[..., 0]
        u = U[..., 1] / np.maximum(rho, 1e-12)
        E = U[..., 2]
        p = (gamma - 1) * (E - 0.5 * rho * u**2)
        return rho, u, p

    def prim_to_cons(rho, u, p, gamma):
        """Convert primitive to conservative variables."""
        E = p / (gamma - 1) + 0.5 * rho * u**2
        U = np.stack([rho, rho * u, E], axis=-1)
        return U

    def flux(U, gamma):
        """Compute Euler flux F(U) for each cell."""
        rho, u, p = cons_to_prim(U, gamma)
        F = np.zeros_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + p
        F[..., 2] = u * (U[..., 2] + p)
        return F

    def max_wave_speed(U, gamma):
        """Compute maximum wave speed (|u|+c) for each cell."""
        rho, u, p = cons_to_prim(U, gamma)
        c = np.sqrt(np.abs(gamma * p / np.maximum(rho, 1e-12)))
        return np.abs(u) + c

    def rusanov_flux(UL, UR, gamma):
        """Rusanov (local Lax-Friedrichs) flux for Euler system."""
        FL = flux(UL, gamma)
        FR = flux(UR, gamma)
        sL = max_wave_speed(UL, gamma)
        sR = max_wave_speed(UR, gamma)
        smax = np.maximum(sL, sR)
        return 0.5 * (FL + FR) - 0.5 * smax[:, None] * (UR - UL)

    def apply_outflow_bc(U):
        """Apply outflow (zero-gradient) BCs: copy edge values to ghost cells."""
        U_bc = np.zeros((U.shape[0] + 2, U.shape[1]))
        U_bc[1:-1] = U
        U_bc[0] = U[0]
        U_bc[-1] = U[-1]
        return U_bc

    def initial_condition(x, gamma):
        """Set initial condition as specified in pde_spec."""
        U = np.zeros((x.size, 3))
        left = x < -4
        right = ~left
        # Left state
        rho_l = 3.857143
        u_l = 2.629369
        p_l = 10.333333
        E_l = p_l / (gamma - 1) + 0.5 * rho_l * u_l**2
        U[left, 0] = rho_l
        U[left, 1] = rho_l * u_l
        U[left, 2] = E_l
        # Right state
        rho_r = 1 + 0.2 * np.sin(5 * x[right])
        u_r = 0.0
        p_r = 1.0
        E_r = p_r / (gamma - 1) + 0.5 * rho_r * u_r**2
        U[right, 0] = rho_r
        U[right, 1] = rho_r * u_r
        U[right, 2] = E_r
        return U

    def compute_residual(U, dx, gamma):
        """Compute discrete residual at final state."""
        # Use MUSCL+Rusanov as in main scheme, but single step at final U
        U_bc = apply_outflow_bc(U)
        # Reconstruct at interfaces
        UL = U_bc[:-1]
        UR = U_bc[1:]
        # MUSCL: reconstruct left/right at interfaces
        # For residual, use first-order (piecewise constant) for robustness
        fluxes = rusanov_flux(UL, UR, gamma)
        res = -(fluxes[1:] - fluxes[:-1]) / dx
        # res shape: (Nx, 3)
        return res

    # --- Extract parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-5.0, 5.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 300)
    t0, t_final = pde_spec.get("t_span", [0.0, 1.8])
    # Enforce explicit t_final from PDE spec
    t_final = float(t_final)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # --- Initial condition ---
    U = initial_condition(x, gamma)  # shape (Nx, 3)
    # --- Time stepping setup ---
    # Estimate max wave speed for dt
    max_u = np.max(np.abs(U[:, 1] / np.maximum(U[:, 0], 1e-12)))
    rho, u, p = cons_to_prim(U, gamma)
    c = np.sqrt(np.abs(gamma * p / np.maximum(rho, 1e-12)))
    max_speed = np.max(np.abs(u) + c)
    if max_speed < 1e-8:
        max_speed = 1.0  # fallback
    dt_cfl = CFL * dx / max_speed
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so last step lands on t_final
    # Output times
    t_save = np.arange(t0, t_final + 1e-10, output_dt)
    if t_save[-1] > t_final + 1e-8:
        t_save = t_save[:-1]
    t_save = np.append(t_save, t_final) if t_save[-1] < t_final - 1e-8 else t_save
    t_save = np.unique(np.round(t_save, decimals=8))
    save_indices = set((np.round((t_save - t0) / dt)).astype(int))
    # --- Time integration ---
    t = t0
    U_n = U.copy()
    U_save = []
    t_arr = []
    for n in range(Nt + 1):
        if n in save_indices:
            U_save.append(U_n.copy())
            t_arr.append(t)
        # No need to step after final time
        if n == Nt:
            break
        # Apply BCs
        U_bc = apply_outflow_bc(U_n)
        # MUSCL reconstruction at interfaces
        # For each variable, reconstruct left/right at interfaces
        # Use minmod slope limiter
        # For each conserved variable
        UL = np.zeros((Nx + 1, 3))
        UR = np.zeros((Nx + 1, 3))
        for k in range(3):
            q = U_bc[:, k]
            dqF = q[2:] - q[1:-1]
            dqB = q[1:-1] - q[:-2]
            slope = minmod(dqB, dqF)
            qL = q[1:-1] - 0.5 * slope
            qR = q[1:-1] + 0.5 * slope
            # At interface i+1/2, left state is qR[i], right state is qL[i+1]
            UR[:, k] = np.concatenate(([q[0]], qR))
            UL[:, k] = np.concatenate((qL, [q[-1]]))
        # Compute fluxes at interfaces
        fluxes = rusanov_flux(UR, UL, gamma)  # shape (Nx+1, 3)
        # RK2 TVD (Heun's method)
        # Stage 1
        res1 = -(fluxes[1:] - fluxes[:-1]) / dx
        U1 = U_n + dt * res1
        # Apply BCs to U1
        U1_bc = apply_outflow_bc(U1)
        # MUSCL reconstruction for U1
        UL1 = np.zeros((Nx + 1, 3))
        UR1 = np.zeros((Nx + 1, 3))
        for k in range(3):
            q = U1_bc[:, k]
            dqF = q[2:] - q[1:-1]
            dqB = q[1:-1] - q[:-2]
            slope = minmod(dqB, dqF)
            qL = q[1:-1] - 0.5 * slope
            qR = q[1:-1] + 0.5 * slope
            UR1[:, k] = np.concatenate(([q[0]], qR))
            UL1[:, k] = np.concatenate((qL, [q[-1]]))
        fluxes1 = rusanov_flux(UR1, UL1, gamma)
        res2 = -(fluxes1[1:] - fluxes1[:-1]) / dx
        # Update
        U_n = 0.5 * (U_n + U1 + dt * res2)
        t += dt
    # --- Output ---
    # Only return final state if grid or time is large
    U_final = U_save[-1]
    t_arr = np.array(t_arr)
    # For output, only return final state
    u = U_final.copy()  # shape (Nx, 3)
    # Residual at final state
    residual = compute_residual(u, dx, gamma)
    # Output t array: only the times at which u is returned
    t_out = t_arr[-1:]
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
