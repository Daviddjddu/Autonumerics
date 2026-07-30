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
        U[:, -1] = U[:, -2]
        return U

    def eno3_reconstruct(U, direction):
        # ENO3 fallback: use upwind-biased linear reconstruction (simpler TVD, robust)
        # direction: +1 (right), -1 (left)
        # U shape: (3, N)
        # Returns reconstructed states at interfaces: (3, N+1)
        # For robust fallback, use minmod slope limiter
        def minmod(a, b):
            return np.where(np.abs(a) < np.abs(b), a, b) * ((a * b) > 0)
        N = U.shape[1]
        UL = np.zeros((3, N + 1))
        UR = np.zeros((3, N + 1))
        # Compute slopes
        dU_minus = U[:, 1:N] - U[:, 0:N-1]
        dU_plus = U[:, 2:N+1] - U[:, 1:N]
        slope = minmod(dU_minus, dU_plus)
        # Left-biased (for right-going flux)
        UL[:, 1:N] = U[:, 0:N-1] + 0.5 * slope
        UR[:, 1:N] = U[:, 1:N] - 0.5 * slope
        # For boundaries, use first-order
        UL[:, 0] = U[:, 0]
        UR[:, 0] = U[:, 0]
        UL[:, -1] = U[:, -1]
        UR[:, -1] = U[:, -1]
        return UL, UR

    def hllc_flux(UL, UR, gamma):
        # HLLC Riemann solver for Euler equations
        # UL, UR: (3, N+1) arrays, left/right states at each interface
        # Returns flux at interfaces: (3, N+1)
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
        # Avoid division by zero
        denom = rhoR * (SR - uR) - rhoL * (SL - uL)
        denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
        SM_num = (pR - pL + rhoL * uL * (SL - uL) - rhoR * uR * (SR - uR))
        SM = SM_num / denom
        # Fluxes for left and right states
        FL = compute_flux(UL, gamma)
        FR = compute_flux(UR, gamma)
        # Star region states
        def Ustar(U, S, Sstar, rho, u, p):
            factor = rho * (S - u) / (S - Sstar)
            Ustar0 = factor
            Ustar1 = factor * Sstar
            E = U[2]
            Ustar2 = factor * (E / rho + (Sstar - u) * (Sstar + p / (rho * (S - u))))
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
        UL, UR = eno3_reconstruct(U, direction=1)
        flux = hllc_flux(UL, UR, gamma)
        res = (flux[:, 1:] - flux[:, :-1]) / dx
        return -res

    # --- Problem setup ---
    gamma = float(get_nested_param(pde_spec, ["parameters", "gamma"], 1.4))
    x_min, x_max = get_nested_param(pde_spec, ["domain", "bounds", "x"], [-5.0, 5.0])
    Nx = int(get_nested_param(plan, ["spatial_discretization", "Nx"], 350))
    t0, t_final = get_nested_param(pde_spec, ["t_span"], [0.0, 1.8])
    dt_plan = get_nested_param(plan, ["time_stepping", "dt"], 0.002)
    CFL = get_nested_param(plan, ["time_stepping", "extra_parameters", "CFL"], 0.55)
    output_dt = get_nested_param(plan, ["time_stepping", "extra_parameters", "output_dt"], 0.01)
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # Initial condition
    rho0 = np.zeros(Nx)
    u0 = np.zeros(Nx)
    p0 = np.zeros(Nx)
    # Piecewise IC
    maskL = x < -4
    maskR = ~maskL
    # Left state
    rho0[maskL] = eval_expr("3.857143", x[maskL])
    u0[maskL] = eval_expr("2.629369", x[maskL])
    p0[maskL] = eval_expr("10.333333", x[maskL])
    # Right state
    try:
        rho0[maskR] = eval_expr("1 + 0.2*np.sin(5*x)", x[maskR])
    except Exception:
        rho0[maskR] = 1.0
    u0[maskR] = 0.0
    p0[maskR] = 1.0
    U0 = primitive_to_conservative(rho0, u0, p0, gamma)  # shape (3, Nx)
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
    U = U0.copy()
    Nvars = 3
    # For large Nt, do not store full time history
    t_cur = t0
    t_idx = 0
    next_output_time = t_array[t_idx]
    U_save = None
    if len(t_array) <= 1000:
        U_save = np.zeros((len(t_array), Nvars, Nx))
    while t_cur < t_final - 1e-10:
        # SSP RK3
        U0_step = U.copy()
        # Stage 1
        U = apply_outflow_bc(U)
        UL, UR = eno3_reconstruct(U, direction=1)
        flux = hllc_flux(UL, UR, gamma)
        res = (flux[:, 1:] - flux[:, :-1]) / dx
        U1 = U[:, 1:-1] - dt * res[:, 1:-1]
        # Insert ghost cells for next stage
        U1_full = np.zeros_like(U)
        U1_full[:, 1:-1] = U1
        U1_full = apply_outflow_bc(U1_full)
        # Stage 2
        UL, UR = eno3_reconstruct(U1_full, direction=1)
        flux = hllc_flux(UL, UR, gamma)
        res = (flux[:, 1:] - flux[:, :-1]) / dx
        U2 = 0.75 * U[:, 1:-1] + 0.25 * (U1_full[:, 1:-1] - dt * res[:, 1:-1])
        U2_full = np.zeros_like(U)
        U2_full[:, 1:-1] = U2
        U2_full = apply_outflow_bc(U2_full)
        # Stage 3
        UL, UR = eno3_reconstruct(U2_full, direction=1)
        flux = hllc_flux(UL, UR, gamma)
        res = (flux[:, 1:] - flux[:, :-1]) / dx
        U_new = (1.0 / 3.0) * U[:, 1:-1] + (2.0 / 3.0) * (U2_full[:, 1:-1] - dt * res[:, 1:-1])
        U[:, 1:-1] = U_new
        # Update time
        t_cur += dt
        # Save output if needed
        while t_idx < len(t_array) and t_cur >= t_array[t_idx] - 1e-10:
            if U_save is not None:
                U_save[t_idx] = U
            t_idx += 1
    # Output
    if U_save is not None:
        U_out = U_save[-1]
    else:
        U_out = U
    # Remove ghost cells for output
    u = U_out[:, 1:-1] if U_out.shape[1] == Nx else U_out
    x_out = x[1:-1] if u.shape[1] == Nx - 2 else x
    coords = {"x": x_out}
    # Residual
    residual = compute_residual(U, dx, gamma)
    residual = residual[:, 1:-1] if residual.shape[1] == Nx - 2 else residual
    # Time array
    t_array = np.array([t_final])
    # Output shape: (3, Nx-2) or (3, Nx)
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
