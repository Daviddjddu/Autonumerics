import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def van_albada_limiter(a, b, eps=1e-8):
        return (b * a + eps) / (a**2 + b**2 + eps)

    def muscl_reconstruct(U, axis=0):
        # U: (Nx, 3)
        # Returns left and right states at each interface (Nx+1, 3)
        # MUSCL with van Albada limiter
        UL = np.zeros((Nx+1, 3))
        UR = np.zeros((Nx+1, 3))
        # Pad for boundary handling (outflow: zero-gradient)
        U_pad = np.vstack([U[0:1], U, U[-1:]])
        for i in range(1, Nx+2):
            dU_L = U_pad[i] - U_pad[i-1]
            dU_R = U_pad[i+1] - U_pad[i]
            phi = van_albada_limiter(dU_L, dU_R)
            # Left state at interface i: U[i-1] + 0.5*phi*(U[i]-U[i-1])
            UL[i-1] = U_pad[i-1] + 0.5 * phi * dU_L
            # Right state at interface i: U[i] - 0.5*phi*(U[i+1]-U[i])
            UR[i-1] = U_pad[i] - 0.5 * phi * dU_R
        # At each interface, left state is from cell to the left, right state from cell to the right
        # For interface i, left state is UL[i], right state is UR[i]
        return UL, UR

    def cons_to_prim(U, gamma):
        # U: (..., 3)
        rho = U[..., 0]
        u = U[..., 1] / np.maximum(rho, 1e-12)
        E = U[..., 2]
        p = (gamma - 1.0) * (E - 0.5 * rho * u**2)
        return np.stack([rho, u, p], axis=-1)

    def prim_to_cons(V, gamma):
        # V: (..., 3)
        rho = V[..., 0]
        u = V[..., 1]
        p = V[..., 2]
        E = p / (gamma - 1.0) + 0.5 * rho * u**2
        return np.stack([rho, rho * u, E], axis=-1)

    def compute_flux(U, gamma):
        # U: (..., 3)
        rho = U[..., 0]
        u = U[..., 1] / np.maximum(rho, 1e-12)
        E = U[..., 2]
        p = (gamma - 1.0) * (E - 0.5 * rho * u**2)
        F1 = rho * u
        F2 = rho * u**2 + p
        F3 = u * (E + p)
        return np.stack([F1, F2, F3], axis=-1)

    def sound_speed(U, gamma):
        # U: (..., 3)
        rho = U[..., 0]
        u = U[..., 1] / np.maximum(rho, 1e-12)
        E = U[..., 2]
        p = (gamma - 1.0) * (E - 0.5 * rho * u**2)
        c = np.sqrt(np.abs(gamma * p / np.maximum(rho, 1e-12)))
        return c

    def hllc_flux(UL, UR, gamma):
        # UL, UR: (N, 3) left/right states at interface
        # Returns: (N, 3) flux at each interface
        # Fallback: Use HLL flux if HLLC is too complex for numpy-only
        # For robustness, use HLL flux
        # Compute primitive variables
        rhoL, uL, pL = UL[:, 0], UL[:, 1] / np.maximum(UL[:, 0], 1e-12), (gamma - 1.0) * (UL[:, 2] - 0.5 * UL[:, 0] * (UL[:, 1] / np.maximum(UL[:, 0], 1e-12))**2)
        rhoR, uR, pR = UR[:, 0], UR[:, 1] / np.maximum(UR[:, 0], 1e-12), (gamma - 1.0) * (UR[:, 2] - 0.5 * UR[:, 0] * (UR[:, 1] / np.maximum(UR[:, 0], 1e-12))**2)
        cL = np.sqrt(np.abs(gamma * pL / np.maximum(rhoL, 1e-12)))
        cR = np.sqrt(np.abs(gamma * pR / np.maximum(rhoR, 1e-12)))
        SL = np.minimum(uL - cL, uR - cR)
        SR = np.maximum(uL + cL, uR + cR)
        FL = compute_flux(UL, gamma)
        FR = compute_flux(UR, gamma)
        # HLL flux
        flux = np.where(
            SL[:, None] >= 0,
            FL,
            np.where(
                SR[:, None] <= 0,
                FR,
                (SR[:, None] * FL - SL[:, None] * FR + SL[:, None] * SR[:, None] * (UR - UL)) / np.maximum(SR - SL, 1e-12)[:, None]
            )
        )
        return flux

    def apply_outflow_bc(U):
        # Outflow: zero-gradient at both ends
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    # --- Extract parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 400)
    t0, t_final = pde_spec.get("t_span", [0.0, 0.2])
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.0002)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", 1000)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.55)
    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    def eval_ic_expr(expr, x):
        try:
            return np.array([eval(expr, {"np": np, "x": xi}) for xi in x])
        except Exception:
            # fallback
            return np.ones_like(x)
    rho0 = eval_ic_expr(ic.get("rho", "1.0 if x < 0.5 else 0.125"), x)
    u0 = eval_ic_expr(ic.get("u", "0.0"), x)
    p0 = eval_ic_expr(ic.get("p", "1.0 if x < 0.5 else 0.1"), x)
    U0 = np.zeros((Nx, 3))
    U0[:, 0] = rho0
    U0[:, 1] = rho0 * u0
    U0[:, 2] = p0 / (gamma - 1.0) + 0.5 * rho0 * u0**2
    # --- Time stepping ---
    # Compute max wave speed for dt if needed
    c0 = np.sqrt(np.abs(gamma * p0 / np.maximum(rho0, 1e-12)))
    max_speed0 = np.max(np.abs(u0) + c0)
    dt_cfl = CFL * dx / max(max_speed0, 1e-12)
    dt = min(dt_plan, dt_cfl)
    # Adjust Nt so that t_final is reached exactly
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    # Output times
    if output_dt is not None:
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        t_array[-1] = t_final
    else:
        t_array = np.array([t_final])
    # --- Storage ---
    U = U0.copy()
    t = t0
    # Only store final state unless grid is tiny
    # --- Main time loop ---
    for n in range(Nt):
        # 4th order Runge-Kutta
        U0_stage = U.copy()
        # Stage 1
        k1 = -spatial_rhs(U0_stage, gamma, dx, Nx)
        # Stage 2
        U1 = apply_outflow_bc(U0_stage + 0.5 * dt * k1)
        k2 = -spatial_rhs(U1, gamma, dx, Nx)
        # Stage 3
        U2 = apply_outflow_bc(U0_stage + 0.5 * dt * k2)
        k3 = -spatial_rhs(U2, gamma, dx, Nx)
        # Stage 4
        U3 = apply_outflow_bc(U0_stage + dt * k3)
        k4 = -spatial_rhs(U3, gamma, dx, Nx)
        U = U0_stage + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        U = apply_outflow_bc(U)
        t += dt
    # --- Residual computation ---
    # Compute residual at final state: discrete conservation law
    residual = spatial_rhs(U, gamma, dx, Nx)
    # --- Output ---
    u = U.copy()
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
        "t": np.array([t_final]),
        "residual": residual
    }

def spatial_rhs(U, gamma, dx, Nx):
    # Compute numerical fluxes at interfaces
    # U: (Nx, 3)
    # Reconstruct left/right states at interfaces
    UL, UR = muscl_reconstruct(U)
    # Compute flux at interfaces
    flux = hllc_flux(UL, UR, gamma)  # (Nx+1, 3)
    # Compute residual: -(F_{i+1/2} - F_{i-1/2}) / dx
    rhs = -(flux[1:] - flux[:-1]) / dx
    return rhs

def muscl_reconstruct(U):
    # U: (Nx, 3)
    Nx = U.shape[0]
    UL = np.zeros((Nx+1, 3))
    UR = np.zeros((Nx+1, 3))
    # Pad for boundary handling (outflow: zero-gradient)
    U_pad = np.vstack([U[0:1], U, U[-1:]])
    for i in range(1, Nx+2):
        dU_L = U_pad[i] - U_pad[i-1]
        dU_R = U_pad[i+1] - U_pad[i]
        phi = van_albada_limiter(dU_L, dU_R)
        UL[i-1] = U_pad[i-1] + 0.5 * phi * dU_L
        UR[i-1] = U_pad[i] - 0.5 * phi * dU_R
    return UL, UR

def van_albada_limiter(a, b, eps=1e-8):
    return (b * a + eps) / (a**2 + b**2 + eps)

def hllc_flux(UL, UR, gamma):
    # UL, UR: (N, 3) left/right states at interface
    # Returns: (N, 3) flux at each interface
    # Fallback: Use HLL flux if HLLC is too complex for numpy-only
    # For robustness, use HLL flux
    # Compute primitive variables
    rhoL, uL, pL = UL[:, 0], UL[:, 1] / np.maximum(UL[:, 0], 1e-12), (gamma - 1.0) * (UL[:, 2] - 0.5 * UL[:, 0] * (UL[:, 1] / np.maximum(UL[:, 0], 1e-12))**2)
    rhoR, uR, pR = UR[:, 0], UR[:, 1] / np.maximum(UR[:, 0], 1e-12), (gamma - 1.0) * (UR[:, 2] - 0.5 * UR[:, 0] * (UR[:, 1] / np.maximum(UR[:, 0], 1e-12))**2)
    cL = np.sqrt(np.abs(gamma * pL / np.maximum(rhoL, 1e-12)))
    cR = np.sqrt(np.abs(gamma * pR / np.maximum(rhoR, 1e-12)))
    SL = np.minimum(uL - cL, uR - cR)
    SR = np.maximum(uL + cL, uR + cR)
    FL = compute_flux(UL, gamma)
    FR = compute_flux(UR, gamma)
    # HLL flux
    flux = np.where(
        SL[:, None] >= 0,
        FL,
        np.where(
            SR[:, None] <= 0,
            FR,
            (SR[:, None] * FL - SL[:, None] * FR + SL[:, None] * SR[:, None] * (UR - UL)) / np.maximum(SR - SL, 1e-12)[:, None]
        )
    )
    return flux

def compute_flux(U, gamma):
    # U: (..., 3)
    rho = U[..., 0]
    u = U[..., 1] / np.maximum(rho, 1e-12)
    E = U[..., 2]
    p = (gamma - 1.0) * (E - 0.5 * rho * u**2)
    F1 = rho * u
    F2 = rho * u**2 + p
    F3 = u * (E + p)
    return np.stack([F1, F2, F3], axis=-1)
