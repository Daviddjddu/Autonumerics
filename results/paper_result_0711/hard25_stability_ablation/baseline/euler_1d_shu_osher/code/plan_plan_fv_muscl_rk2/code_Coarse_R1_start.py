import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for MUSCL reconstruction."""
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    def primitive_to_conserved(rho, u, p, gamma):
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        return np.stack([rho, rho * u, E], axis=0)

    def conserved_to_primitive(U, gamma):
        rho = U[0]
        u = U[1] / np.where(rho != 0, rho, 1e-16)
        E = U[2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
        return rho, u, p

    def flux(U, gamma):
        rho, u, p = conserved_to_primitive(U, gamma)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u ** 2 + p
        F[2] = u * (U[2] + p)
        return F

    def sound_speed(rho, p, gamma):
        return np.sqrt(np.abs(gamma * p / np.where(rho != 0, rho, 1e-16)))

    def apply_outflow_bc(U):
        # Outflow: zero-gradient (copy boundary cell values to ghost cells)
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
        return U

    def muscl_reconstruct(U, gamma):
        # MUSCL reconstruction with minmod limiter
        # U shape: (3, Nx+2)
        UL = np.zeros_like(U)
        UR = np.zeros_like(U)
        # Compute slopes
        dU_minus = U[:, 1:-2] - U[:, 0:-3]
        dU_plus = U[:, 2:-1] - U[:, 1:-2]
        slope = minmod(dU_minus, dU_plus)
        # Left state at i+1/2: UL[:, i+1] = U[:, i+1] - 0.5 * slope[:, i]
        # Right state at i-1/2: UR[:, i] = U[:, i] + 0.5 * slope[:, i-1]
        # For interface i+1/2, left is cell i+1, right is cell i
        UL[:, 1:-1] = U[:, 1:-1] - 0.5 * slope
        UR[:, 1:-1] = U[:, 1:-1] + 0.5 * slope
        # For boundaries, just use first-order (copy cell value)
        UL[:, 0] = U[:, 0]
        UR[:, 0] = U[:, 0]
        UL[:, -1] = U[:, -1]
        UR[:, -1] = U[:, -1]
        return UL, UR

    def rusanov_flux(UL, UR, gamma):
        # UL, UR: (3, N_interfaces)
        # Compute primitive variables
        rhoL, uL, pL = conserved_to_primitive(UL, gamma)
        rhoR, uR, pR = conserved_to_primitive(UR, gamma)
        FL = flux(UL, gamma)
        FR = flux(UR, gamma)
        # Compute max wave speed at each interface
        aL = sound_speed(rhoL, pL, gamma)
        aR = sound_speed(rhoR, pR, gamma)
        smax = np.maximum(np.abs(uL) + aL, np.abs(uR) + aR)
        # Rusanov flux
        F = 0.5 * (FL + FR) - 0.5 * smax * (UR - UL)
        return F

    def compute_residual(U, dx, gamma):
        # Compute residual: - (F_{i+1/2} - F_{i-1/2}) / dx
        # U shape: (3, Nx+2)
        UL, UR = muscl_reconstruct(U, gamma)
        F_half = rusanov_flux(UR[:, :-1], UL[:, 1:], gamma)  # F_{i+1/2}
        res = -(F_half[:, 1:] - F_half[:, :-1]) / dx  # shape (3, Nx)
        return res

    # --- Extract parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    domain = pde_spec.get("domain", {})
    x_min = float(domain.get("x_min", domain.get("bounds", {}).get("x", [0, 1])[0]))
    x_max = float(domain.get("x_max", domain.get("bounds", {}).get("x", [0, 1])[1]))
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 300))
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)

    # --- Grid setup ---
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, Nx)  # cell centers
    # Add 2 ghost cells on each side for boundary conditions
    x_ghost = np.concatenate(([x[0] - dx], x, [x[-1] + dx]))
    Nx_tot = Nx + 2  # including ghost cells

    # --- Initial condition ---
    # Piecewise: x < -4: (rho,u,p) = (3.857143, 2.629369, 10.333333)
    #            x >=-4: (rho,u,p) = (1 + 0.2*np.sin(5*x), 0, 1)
    rho0 = np.where(x < -4, 3.857143, 1 + 0.2 * np.sin(5 * x))
    u0 = np.where(x < -4, 2.629369, 0.0)
    p0 = np.where(x < -4, 10.333333, 1.0)
    U0 = primitive_to_conserved(rho0, u0, p0, gamma)  # shape (3, Nx)

    # Add ghost cells (copy boundary values for outflow)
    U = np.zeros((3, Nx_tot))
    U[:, 1:-1] = U0
    U[:, 0] = U0[:, 0]
    U[:, -1] = U0[:, -1]

    # --- Time stepping setup ---
    # Estimate max wave speed for dt if not given
    rho_init, u_init, p_init = conserved_to_primitive(U[:, 1:-1], gamma)
    a_init = sound_speed(rho_init, p_init, gamma)
    max_speed = np.max(np.abs(u_init) + a_init)
    if max_speed < 1e-8:
        max_speed = 1.0
    dt_cfl = CFL * dx / max_speed
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl  # Reduce dt for stability
    else:
        dt = dt_cfl
    # Ensure we hit t_final exactly
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Output times
    if output_dt is not None:
        t_save = np.arange(t0, t_final + 1e-10, output_dt)
        if t_save[-1] < t_final:
            t_save = np.append(t_save, t_final)
    else:
        t_save = np.array([t0, t_final])

    # --- Main time-stepping loop (TVD-RK2, finite volume, MUSCL, Rusanov) ---
    U_curr = U.copy()
    t_curr = t0
    save_indices = set(np.searchsorted(t_array, t_save))
    U_save = []
    t_save_list = []
    for n in range(Nt):
        # Stage 1
        U_curr = apply_outflow_bc(U_curr)
        UL, UR = muscl_reconstruct(U_curr, gamma)
        F_half = rusanov_flux(UR[:, :-1], UL[:, 1:], gamma)  # F_{i+1/2}
        res = -(F_half[:, 1:] - F_half[:, :-1]) / dx  # shape (3, Nx)
        U1 = U_curr[:, 1:-1] + dt * res
        # Stage 2
        U_tmp = np.zeros_like(U_curr)
        U_tmp[:, 1:-1] = U1
        U_tmp = apply_outflow_bc(U_tmp)
        UL2, UR2 = muscl_reconstruct(U_tmp, gamma)
        F_half2 = rusanov_flux(UR2[:, :-1], UL2[:, 1:], gamma)
        res2 = -(F_half2[:, 1:] - F_half2[:, :-1]) / dx
        U2 = 0.5 * (U_curr[:, 1:-1] + U1 + dt * res2)
        # Update
        U_curr[:, 1:-1] = U2
        t_curr += dt
        # Save if needed
        if (n + 1) in save_indices:
            U_save.append(U_curr[:, 1:-1].copy())
            t_save_list.append(t_array[n + 1])
    # Always save final state
    if len(U_save) == 0 or t_save_list[-1] < t_final - 1e-10:
        U_save.append(U_curr[:, 1:-1].copy())
        t_save_list.append(t_final)
    # Output: only final state unless grid is tiny
    u = U_save[-1]  # shape (3, Nx)
    t_array_out = np.array(t_save_list)
    coords = {"x": x}
    # --- Residual computation at final state ---
    # Pad u with ghost cells for residual
    U_pad = np.zeros((3, Nx_tot))
    U_pad[:, 1:-1] = u
    U_pad[:, 0] = u[:, 0]
    U_pad[:, -1] = u[:, -1]
    residual = compute_residual(U_pad, dx, gamma)
    # --- Output sanitation ---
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
        "t": t_array_out,
        "residual": residual
    }
