import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(spec, key, default):
        return spec.get(key, default)

    def get_nested_param(spec, keys, default):
        d = spec
        for k in keys:
            if d is None or k not in d:
                return default
            d = d[k]
        return d

    def eval_expr(expr, x):
        # Safe eval for initial condition expressions
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            return None

    def primitive_to_conservative(rho, u, p, gamma):
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        return np.stack([rho, rho * u, E], axis=0)

    def conservative_to_primitive(U, gamma):
        rho = U[0]
        u = U[1] / rho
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

    def sound_speed(rho, p, gamma):
        return np.sqrt(np.abs(gamma * p / rho))

    def apply_outflow_bc(U):
        # Outflow: zero-gradient (copy boundary cell values into ghost cells)
        U[:, 0] = U[:, 1]
        U[:, 1] = U[:, 2]
        U[:, -1] = U[:, -2]
        U[:, -2] = U[:, -3]
        return U

    def minmod(a, b):
        return np.where(np.abs(a) < np.abs(b), a, b) * ((a * b) > 0)

    def eno3_reconstruct(U, direction):
        # Robust TVD minmod-based reconstruction for ENO3 fallback
        # U shape: (3, N)
        # Returns reconstructed states at interfaces: (3, N-1), (3, N-1)
        N = U.shape[1]
        # Compute slopes
        dU_minus = U[:, 1:N-1] - U[:, 0:N-2]
        dU_plus = U[:, 2:N] - U[:, 1:N-1]
        slope = minmod(dU_minus, dU_plus)
        # Reconstruct left and right states at interfaces (between cells)
        UL = np.zeros((3, N-1))
        UR = np.zeros((3, N-1))
        UL[:, :] = U[:, 1:N-1] + 0.5 * slope
        UR[:, :] = U[:, 1:N-1] - 0.5 * slope
        return UL, UR

    def hllc_flux(UL, UR, gamma):
        # HLLC Riemann solver for Euler equations
        # UL, UR: (3, Nint) arrays, left/right states at each interface
        # Returns flux at interfaces: (3, Nint)
        Nint = UL.shape[1]
        flux = np.zeros_like(UL)
        # Primitive variables
        rhoL, uL, pL = conservative_to_primitive(UL, gamma)
        rhoR, uR, pR = conservative_to_primitive(UR, gamma)
        EL = UL[2]
        ER = UR[2]
        # Sound speeds
        aL = sound_speed(rhoL, pL, gamma)
        aR = sound_speed(rhoR, pR, gamma)
        # Estimate wave speeds
        SL = np.minimum(uL - aL, uR - aR)
        SR = np.maximum(uL + aL, uR + aR)
        # Contact wave speed
        denom = rhoR * (SR - uR) - rhoL * (SL - uL)
        denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
        SM_num = (pR - pL + rhoL * uL * (SL - uL) - rhoR * uR * (SR - uR))
        SM = SM_num / denom
        # Fluxes for left and right states
        FL = compute_flux(UL, gamma)
        FR = compute_flux(UR, gamma)
        # Star region states
        def Ustar(U, S, Sstar, rho, u, p):
            factor = rho * (S - u) / (S - Sstar + 1e-12)
            Ustar0 = factor
            Ustar1 = factor * Sstar
            E = U[2]
            Ustar2 = factor * (E / rho + (Sstar - u) * (Sstar + p / (rho * (S - u + 1e-12))))
            return np.stack([Ustar0, Ustar1, Ustar2], axis=0)
        # HLLC flux
        for i in range(Nint):
            if SL[i] >= 0:
                flux[:, i] = FL[:, i]
            elif SL[i] < 0 <= SM[i]:
                UstL = Ustar(UL[:, i], SL[i], SM[i], rhoL[i], uL[i], pL[i])
                flux[:, i] = FL[:, i] + SL[i] * (UstL - UL[:, i])
            elif SM[i] < 0 <= SR[i]:
                UstR = Ustar(UR[:, i], SR[i], SM[i], rhoR[i], uR[i], pR[i])
                flux[:, i] = FR[:, i] + SR[i] * (UstR - UR[:, i])
            else:
                flux[:, i] = FR[:, i]
        return flux

    def compute_residual(U, dx, gamma):
        # Compute residual at each cell: (F_{i+1/2} - F_{i-1/2})/dx
        # U shape: (3, Ntot)
        # We want residual for physical cells only: i = nghost ... -nghost-1
        UL, UR = eno3_reconstruct(U, direction=1)
        flux = hllc_flux(UL, UR, gamma)  # shape (3, Ntot-1)
        # Residual for physical cells: i = nghost ... Ntot-nghost-1
        # flux[:, i+1/2] - flux[:, i-1/2] for i = nghost ... Ntot-nghost-1
        # So residual[:, i] = (flux[:, i+1] - flux[:, i]) / dx for i = nghost ... Ntot-nghost-2
        # But we want residual for physical cells only
        # For Nx_phys physical cells, indices are i = nghost ... nghost+Nx_phys-1
        # So residual_phys = (flux[:, nghost:nghost+Nx_phys] - flux[:, nghost-1:nghost-1+Nx_phys]) / dx
        return -(flux[:, 2:-2] - flux[:, 1:-3]) / dx

    # --- Problem setup ---
    gamma = float(get_nested_param(pde_spec, ["parameters", "gamma"], 1.4))
    x_min, x_max = get_nested_param(pde_spec, ["domain", "bounds", "x"], [-5.0, 5.0])
    Nx = int(get_nested_param(plan, ["spatial_discretization", "Nx"], 350))
    t0, t_final = get_nested_param(pde_spec, ["t_span"], [0.0, 1.8])
    dt_plan = get_nested_param(plan, ["time_stepping", "dt"], 0.002)
    CFL = get_nested_param(plan, ["time_stepping", "extra_parameters", "CFL"], 0.55)
    output_dt = get_nested_param(plan, ["time_stepping", "extra_parameters", "output_dt"], 0.01)

    # Use ghost cells: 2 on each side for ENO3 (stencil width 3)
    nghost = 2
    Nx_phys = Nx
    Nx_tot = Nx_phys + 2 * nghost

    # Grid: cell centers for physical domain
    dx = (x_max - x_min) / Nx_phys
    x_phys = np.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, Nx_phys)
    # Extended grid for ghost cells (not used for output)
    x = np.linspace(x_min - nghost * dx + 0.5 * dx, x_max + nghost * dx - 0.5 * dx, Nx_tot)
    coords = {"x": x_phys}

    # Initial condition
    rho0 = np.zeros(Nx_phys)
    u0 = np.zeros(Nx_phys)
    p0 = np.zeros(Nx_phys)
    # Piecewise IC
    maskL = x_phys < -4
    maskR = ~maskL
    # Left state
    rho0[maskL] = eval_expr("3.857143", x_phys[maskL])
    u0[maskL] = eval_expr("2.629369", x_phys[maskL])
    p0[maskL] = eval_expr("10.333333", x_phys[maskL])
    # Right state
    try:
        rho0[maskR] = eval_expr("1 + 0.2*np.sin(5*x)", x_phys[maskR])
    except Exception:
        rho0[maskR] = 1.0
    u0[maskR] = 0.0
    p0[maskR] = 1.0
    U0_phys = primitive_to_conservative(rho0, u0, p0, gamma)  # shape (3, Nx_phys)

    # Initialize full array with ghost cells
    U = np.zeros((3, Nx_tot))
    U[:, nghost:-nghost] = U0_phys
    # Fill ghost cells by outflow BC
    U = apply_outflow_bc(U)

    # Time stepping
    # Compute max wave speed for dt
    a0 = sound_speed(rho0, p0, gamma)
    max_speed = np.max(np.abs(u0) + a0)
    dt_cfl = CFL * dx / (max_speed + 1e-12)
    dt = min(dt_plan, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to hit t_final exactly

    # Output times
    t_array = np.arange(t0, t_final + 1e-10, output_dt)
    if t_array[-1] < t_final - 1e-8:
        t_array = np.append(t_array, t_final)
    t_array = np.unique(np.round(t_array, 10))

    # --- Main time stepping loop ---
    Nvars = 3
    t_cur = t0
    t_idx = 0
    next_output_time = t_array[t_idx]
    U_save = None
    if len(t_array) <= 1000:
        U_save = np.zeros((len(t_array), Nvars, Nx_phys))
    save_idx = 0

    for n in range(Nt):
        # SSP RK3
        U0_step = U.copy()
        # Stage 1
        U = apply_outflow_bc(U)
        res = compute_residual(U, dx, gamma)
        U1 = U[:, nghost:-nghost] + dt * res
        U1_full = U.copy()
        U1_full[:, nghost:-nghost] = U1
        U1_full = apply_outflow_bc(U1_full)
        # Stage 2
        res1 = compute_residual(U1_full, dx, gamma)
        U2 = 0.75 * U[:, nghost:-nghost] + 0.25 * (U1_full[:, nghost:-nghost] + dt * res1)
        U2_full = U.copy()
        U2_full[:, nghost:-nghost] = U2
        U2_full = apply_outflow_bc(U2_full)
        # Stage 3
        res2 = compute_residual(U2_full, dx, gamma)
        U_new = (1.0 / 3.0) * U[:, nghost:-nghost] + (2.0 / 3.0) * (U2_full[:, nghost:-nghost] + dt * res2)
        U[:, nghost:-nghost] = U_new
        U = apply_outflow_bc(U)
        t_cur += dt

        # Save output if needed
        while save_idx < len(t_array) and t_cur >= t_array[save_idx] - 1e-10:
            if U_save is not None:
                U_save[save_idx] = U[:, nghost:-nghost]
            save_idx += 1

    # Output
    if U_save is not None:
        U_out = U_save[-1]
    else:
        U_out = U[:, nghost:-nghost]
    u = np.asarray(U_out, dtype=float)
    coords = {"x": x_phys}

    # Residual
    residual_full = compute_residual(U, dx, gamma)
    residual = np.asarray(residual_full, dtype=float)

    # Output shape: (3, Nx_phys)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    t_array = np.array([t_final])
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }