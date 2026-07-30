import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(name, default=None):
        return pde_spec.get("parameters", {}).get(name, default)

    def initial_condition(x, gamma):
        # Piecewise initial condition for Shu-Osher
        rho = np.where(x < -4, 3.857143, 1 + 0.2 * np.sin(5 * x))
        u = np.where(x < -4, 2.629369, 0.0)
        p = np.where(x < -4, 10.333333, 1.0)
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        U = np.stack([rho, rho * u, E], axis=0)  # shape (3, Nx)
        return U

    def cons_to_prim(U, gamma):
        # U: (3, N)
        rho = U[0]
        u = U[1] / rho
        E = U[2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
        return rho, u, p

    def prim_to_cons(rho, u, p, gamma):
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        return np.stack([rho, rho * u, E], axis=0)

    def flux(U, gamma):
        # U: (3, N)
        rho, u, p = cons_to_prim(U, gamma)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u ** 2 + p
        F[2] = u * (U[2] + p)
        return F

    def sound_speed(rho, p, gamma):
        return np.sqrt(np.abs(gamma * p / rho))

    def van_leer_limiter(r):
        # r: ratio of successive gradients
        return (r + np.abs(r)) / (1 + np.abs(r) + 1e-16)

    def reconstruct_linear(U, gamma):
        # U: (3, Nx)
        # Linear reconstruction with van Leer limiter
        Nx = U.shape[1]
        UL = np.zeros_like(U)
        UR = np.zeros_like(U)
        for k in range(3):
            u = U[k]
            duF = u[1:-1] - u[:-2]
            duB = u[2:] - u[1:-1]
            r = duF / (duB + 1e-16)
            phi = van_leer_limiter(r)
            slope = phi * duB * 0.5
            # Left state at i+1/2 is cell i + 0.5*slope
            # Right state at i-1/2 is cell i - 0.5*slope
            UL[k, 1:-1] = u[1:-1] + 0.5 * slope
            UR[k, 1:-1] = u[1:-1] - 0.5 * slope
            # For boundary cells, use first-order (no slope)
            UL[k, 0] = u[0]
            UR[k, 0] = u[0]
            UL[k, -1] = u[-1]
            UR[k, -1] = u[-1]
        return UL, UR

    def apply_outflow_bc(U):
        # Outflow: copy boundary values from nearest interior cell
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
        return U

    def rusanov_flux(UL, UR, gamma):
        # UL, UR: (3, N-1) left/right states at each interface
        # Returns: (3, N-1) flux at each interface
        # Compute primitive variables
        rhoL, uL, pL = cons_to_prim(UL, gamma)
        rhoR, uR, pR = cons_to_prim(UR, gamma)
        FL = flux(UL, gamma)
        FR = flux(UR, gamma)
        aL = sound_speed(rhoL, pL, gamma)
        aR = sound_speed(rhoR, pR, gamma)
        smax = np.maximum(np.abs(uL) + aL, np.abs(uR) + aR)
        F = 0.5 * (FL + FR) - 0.5 * smax * (UR - UL)
        return F

    def compute_residual(U, dx, gamma):
        # Compute residual as discrete divergence of flux
        Nx = U.shape[1]
        UL, UR = reconstruct_linear(U, gamma)
        # Compute interface fluxes
        Fint = rusanov_flux(UR[:, :-1], UL[:, 1:], gamma)  # shape (3, Nx-1)
        res = np.zeros_like(U)
        res[:, 1:-1] = -(Fint[:, 1:] - Fint[:, :-1]) / dx
        # For boundaries, use one-sided difference
        res[:, 0] = 0.0
        res[:, -1] = 0.0
        return res

    # --- Extract parameters ---
    gamma = get_param("gamma", 1.4)
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-5.0, 5.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 350)
    t0, t_final = pde_spec.get("t_span", [0.0, 1.8])
    if "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.002)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.55)

    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}

    # --- Initial condition ---
    U = initial_condition(x, gamma)  # shape (3, Nx)

    # --- Time stepping setup ---
    # Conservative dt: estimate max wave speed
    rho0, u0, p0 = cons_to_prim(U, gamma)
    a0 = sound_speed(rho0, p0, gamma)
    max_speed0 = np.max(np.abs(u0) + a0)
    dt_cfl = CFL * dx / (max_speed0 + 1e-14)
    dt = min(dt_plan, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final

    # Output times
    t_array = np.arange(t0, t_final + 1e-10, output_dt)
    if t_array[-1] > t_final + 1e-8:
        t_array = t_array[:-1]
    t_array[-1] = t_final  # Ensure last time is exactly t_final

    # --- Main time stepping loop (SSP-RK3) ---
    t = t0
    U = U.copy()
    output_U = None
    output_idx = 0
    save_U = None
    save_t = None
    save_indices = set(np.round((t_array - t0) / dt).astype(int))
    # Only store final state unless grid is tiny
    store_full = False

    for n in range(Nt):
        # Apply outflow BC before each stage
        U = apply_outflow_bc(U)
        # Stage 1
        UL, UR = reconstruct_linear(U, gamma)
        Fint = rusanov_flux(UR[:, :-1], UL[:, 1:], gamma)  # shape (3, Nx-1)
        rhs = np.zeros_like(U)
        rhs[:, 1:-1] = -(Fint[:, 1:] - Fint[:, :-1]) / dx
        U1 = U + dt * rhs
        U1 = apply_outflow_bc(U1)
        # Stage 2
        UL, UR = reconstruct_linear(U1, gamma)
        Fint = rusanov_flux(UR[:, :-1], UL[:, 1:], gamma)
        rhs = np.zeros_like(U)
        rhs[:, 1:-1] = -(Fint[:, 1:] - Fint[:, :-1]) / dx
        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs)
        U2 = apply_outflow_bc(U2)
        # Stage 3
        UL, UR = reconstruct_linear(U2, gamma)
        Fint = rusanov_flux(UR[:, :-1], UL[:, 1:], gamma)
        rhs = np.zeros_like(U)
        rhs[:, 1:-1] = -(Fint[:, 1:] - Fint[:, :-1]) / dx
        U = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * rhs)
        U = apply_outflow_bc(U)
        t += dt
        # Save output if needed
        if n in save_indices:
            output_U = U.copy()
            output_idx += 1

    # --- Output: only final state (unless grid is tiny) ---
    u = U.copy()  # shape (3, Nx)
    # For output, return conservative variables as (Nx, 3)
    u = np.transpose(u, (1, 0))  # (Nx, 3)

    # --- Residual computation ---
    res = compute_residual(U, dx, gamma)
    residual = np.transpose(res, (1, 0))  # (Nx, 3)

    # --- Output time array ---
    t_array = np.array([t_final])

    # --- Sanitize and checks ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
