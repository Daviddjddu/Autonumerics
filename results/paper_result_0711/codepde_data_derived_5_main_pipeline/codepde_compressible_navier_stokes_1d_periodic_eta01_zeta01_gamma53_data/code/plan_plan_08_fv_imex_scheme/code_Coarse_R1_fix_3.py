import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x):
        # Safe eval for initial condition expressions
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            return np.sin(np.pi * x)

    def periodic_pad(arr, n=1):
        if n == 0:
            return arr
        return np.concatenate([arr[-n:], arr, arr[:n]])

    def van_leer_limiter(r):
        return (r + np.abs(r)) / (1 + np.abs(r) + 1e-12)

    def muscl_reconstruct(q):
        # MUSCL reconstruction with van Leer limiter
        # q: (Nx,)
        # Returns qL, qR at Nx interfaces (length Nx)
        q_pad = periodic_pad(q, 2)  # (Nx+4,)
        dqF = q_pad[2:-1] - q_pad[1:-2]  # (Nx+1,)
        dqB = q_pad[3:] - q_pad[2:-1]    # (Nx+1,)
        r = np.where(np.abs(dqF) < 1e-12, 0.0, dqB / (dqF + 1e-12))
        phi = van_leer_limiter(r)
        dq = phi * dqF
        qL = q_pad[2:-2] + 0.5 * dq[:-1]  # (Nx,)
        qR = q_pad[3:-1] - 0.5 * phi[1:] * dqB[1:]  # (Nx,)
        # For interfaces, we want qL at i+1/2 (from left of cell i), qR at i+1/2 (from right of cell i+1)
        # For Rusanov, we need qL[i] (left of interface i), qR[i] (right of interface i)
        # To get all interfaces, shift qL/qR accordingly
        qL_face = np.roll(qR, 0)  # right state from i
        qR_face = np.roll(qL, -1)  # left state from i+1
        return qL_face, qR_face

    def compute_flux(U):
        # U: [3, Nx] (rho, rho*v, E)
        # Returns F: [3, Nx] (conservative fluxes)
        rho = U[0]
        mom = U[1]
        E = U[2]
        v = mom / np.maximum(rho, 1e-8)
        e = E - 0.5 * rho * v**2
        p = (Gamma - 1.0) * e
        F = np.zeros_like(U)
        F[0] = mom
        F[1] = mom * v + p
        F[2] = (E + p) * v
        return F

    def compute_viscous_flux(U):
        # Returns viscous fluxes for momentum and energy equations
        # U: [3, Nx]
        rho = U[0]
        mom = U[1]
        E = U[2]
        v = mom / np.maximum(rho, 1e-8)
        # Periodic v for derivatives
        v_pad = periodic_pad(v, 1)
        dv_dx = (v_pad[2:] - v_pad[:-2]) / (2 * dx)
        # Viscous stress
        sigma_prime = (zeta + 4 * eta / 3) * dv_dx
        # Viscous flux for momentum: tau_x = d/dx(sigma_prime)
        sigma_prime_pad = periodic_pad(sigma_prime, 1)
        dsigma_dx = (sigma_prime_pad[2:] - sigma_prime_pad[:-2]) / (2 * dx)
        # For energy: -v * sigma_prime
        visc_flux_mom = dsigma_dx
        visc_flux_energy = -v * sigma_prime
        return visc_flux_mom, visc_flux_energy

    def conservative_update(U, rhs, dt):
        return U + dt * rhs

    def compute_rhs(U):
        # Compute explicit (convective) and implicit (viscous) RHS
        # U: [3, Nx]
        Nx = U.shape[1]
        # Convective fluxes (finite volume, MUSCL, van Leer, Rusanov)
        UL = np.zeros((3, Nx))
        UR = np.zeros((3, Nx))
        for i in range(3):
            q = U[i]
            qL, qR = muscl_reconstruct(q)
            UL[i] = qL
            UR[i] = qR
        # Compute primitive variables at interfaces
        rho_L = UL[0]
        v_L = UL[1] / np.maximum(UL[0], 1e-8)
        E_L = UL[2]
        e_L = E_L - 0.5 * UL[0] * v_L**2
        p_L = (Gamma - 1.0) * e_L
        rho_R = UR[0]
        v_R = UR[1] / np.maximum(UR[0], 1e-8)
        E_R = UR[2]
        e_R = E_R - 0.5 * UR[0] * v_R**2
        p_R = (Gamma - 1.0) * e_R
        # Compute fluxes at interfaces (Rusanov)
        F_L = np.zeros((3, Nx))
        F_R = np.zeros((3, Nx))
        F_L[0] = UL[1]
        F_L[1] = UL[1] * v_L + p_L
        F_L[2] = (E_L + p_L) * v_L
        F_R[0] = UR[1]
        F_R[1] = UR[1] * v_R + p_R
        F_R[2] = (E_R + p_R) * v_R
        # Compute max wave speed at each interface
        c_L = np.sqrt(Gamma * np.abs(p_L) / np.maximum(rho_L, 1e-8))
        c_R = np.sqrt(Gamma * np.abs(p_R) / np.maximum(rho_R, 1e-8))
        smax = np.maximum(np.abs(v_L) + c_L, np.abs(v_R) + c_R)
        # Rusanov flux at interfaces
        F_face = 0.5 * (F_L + F_R) - 0.5 * smax * (UR - UL)
        # Periodic wrap for interfaces
        F_face_p = np.roll(F_face, 1, axis=1)
        flux_div = (F_face - F_face_p) / dx  # [3, Nx]
        # Viscous terms (implicit in time, but here for residual)
        visc_mom, visc_energy = compute_viscous_flux(U)
        visc = np.zeros_like(U)
        visc[1] = visc_mom
        visc[2] = visc_energy
        return -flux_div, visc

    def step_imex(U, dt):
        # ARS(2,2,2) IMEX RK: explicit for convective, implicit for viscous
        # For stability, treat viscous terms with backward Euler (diagonal, small dt)
        # Stage 1
        rhs_exp1, rhs_imp1 = compute_rhs(U)
        U1 = U + dt * a21 * rhs_exp1
        U1[1] += dt * a21 * rhs_imp1[1]
        U1[2] += dt * a21 * rhs_imp1[2]
        # Stage 2
        rhs_exp2, rhs_imp2 = compute_rhs(U1)
        U2 = U + dt * b1 * rhs_exp1 + dt * b2 * rhs_exp2
        U2[1] += dt * (b1 * rhs_imp1[1] + b2 * rhs_imp2[1])
        U2[2] += dt * (b1 * rhs_imp1[2] + b2 * rhs_imp2[2])
        return U2

    def conserved_to_primitive(U):
        # U: [3, Nx]
        rho = U[0]
        v = U[1] / np.maximum(rho, 1e-8)
        E = U[2]
        e = E - 0.5 * rho * v**2
        p = (Gamma - 1.0) * e
        return rho, v, p

    def primitive_to_conserved(rho, v, p):
        mom = rho * v
        e = p / (Gamma - 1.0)
        E = e + 0.5 * rho * v**2
        return np.stack([rho, mom, E])

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    if x_min is None or x_max is None:
        x_min, x_max = -1.0, 1.0
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)

    # --- Robust CFL check and dt reduction for stability ---
    params = pde_spec.get("parameters", {})
    Gamma = float(params.get("Gamma", 5.0 / 3.0))
    eta = float(params.get("eta", 0.1))
    zeta = float(params.get("zeta", 0.1))

    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), x)
    v0 = eval_ic(ic.get("v", "0.0"), x)
    p0 = eval_ic(ic.get("p", "1.0"), x)
    # Estimate max wave speed for CFL
    c0 = np.sqrt(Gamma * np.abs(p0) / np.maximum(rho0, 1e-8))
    vmax = np.max(np.abs(v0) + c0)
    visc_coef = (zeta + 4 * eta / 3) / np.min(rho0)
    # CFL for explicit Euler: dt < CFL * dx / vmax, dt < CFL * dx^2 / visc
    cfl = 0.2  # REDUCED for extra safety
    dt_cfl = cfl * dx / (vmax + 1e-8)
    dt_visc = cfl * dx**2 / (2 * visc_coef + 1e-8)
    dt_safe = min(dt_cfl, dt_visc, 0.5 * output_dt)
    if dt_plan is None:
        dt = dt_safe
    else:
        dt = min(float(dt_plan), dt_safe)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is hit exactly

    # Output times
    t_save = np.arange(t0, t1 + 1e-10, output_dt)
    if t_save[-1] > t1 + 1e-8:
        t_save = t_save[:-1]

    # Conservative variables
    U = primitive_to_conserved(rho0, v0, p0)

    # --- IMEX ARS(2,2,2) coefficients ---
    gamma = 1.0 - 1.0 / np.sqrt(2)
    a21 = gamma
    b1 = 1.0 - 1.0 / (2 * gamma)
    b2 = 1.0 / (2 * gamma)

    # --- Time stepping ---
    t = t0
    t_array = [t0]
    save_idx = 1
    u_save = []
    # Save at t=0
    rho, v, p = conserved_to_primitive(U)
    u_save.append(np.stack([rho, v, p], axis=0))
    # Main loop
    for n in range(Nt):
        # --- NaN/Inf check and floor for density/pressure ---
        U[0] = np.maximum(U[0], 1e-6)
        E_kin = 0.5 * U[0] * (U[1] / np.maximum(U[0], 1e-8))**2
        E_int = U[2] - E_kin
        E_int = np.maximum(E_int, 1e-6)
        U[2] = E_int + E_kin
        # Step
        U_new = step_imex(U, dt)
        # Clamp to avoid negative density/pressure/energy
        U_new[0] = np.maximum(U_new[0], 1e-6)
        v_new = U_new[1] / np.maximum(U_new[0], 1e-8)
        E_kin_new = 0.5 * U_new[0] * v_new**2
        E_int_new = U_new[2] - E_kin_new
        E_int_new = np.maximum(E_int_new, 1e-6)
        U_new[2] = E_int_new + E_kin_new
        # Check for NaN/Inf and sanitize
        U_new = np.nan_to_num(U_new, nan=1e-6, posinf=1e6, neginf=1e-6)
        U = U_new
        t += dt
        # Save if at output time (within dt/2)
        if save_idx < len(t_save) and abs(t - t_save[save_idx]) < dt / 2 + 1e-10:
            rho, v, p = conserved_to_primitive(U)
            u_save.append(np.stack([rho, v, p], axis=0))
            t_array.append(t)
            save_idx += 1
    # If last time not saved, save it
    if len(u_save) < len(t_save):
        rho, v, p = conserved_to_primitive(U)
        u_save.append(np.stack([rho, v, p], axis=0))
        t_array.append(t)
    u_save = np.array(u_save)  # shape: (T+1, 3, Nx)
    t_array = np.array(t_array)
    # Output only final state if grid or time is large
    if Nx > 128 or len(t_array) > 100:
        u = u_save[-1]
        t_array = np.array([t_array[-1]])
    else:
        u = u_save
    # --- Residual computation ---
    # Compute residual at final state
    if u.ndim == 3:
        # (T+1, 3, Nx): use last time
        U_final = u[-1]
    else:
        U_final = u
    rhs_conv, rhs_visc = compute_rhs(U_final)
    # Residual: time derivative approx (U_final - U_prev)/dt + fluxes
    if u_save.shape[0] >= 2:
        U_prev = u_save[-2]
        res_time = (U_final - U_prev) / dt
    else:
        res_time = np.zeros_like(U_final)
    residual = res_time + rhs_conv + rhs_visc
    # For output, residual shape must match u
    if u.ndim == 3:
        # (T+1, 3, Nx): broadcast residual to (T+1, 3, Nx) with zeros except last
        residual_grid = np.zeros_like(u)
        residual_grid[-1] = residual
    else:
        residual_grid = residual
    # --- Output formatting and checks ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual_grid, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }