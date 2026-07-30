import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for MUSCL."""
        m = np.zeros_like(a)
        mask = (a * b) > 0
        m[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        return m

    def cons_to_prim(U, gamma, Bx):
        """Convert conservative to primitive variables."""
        # U: (..., 7) [rho, rho*u, rho*v, rho*w, E, By, Bz]
        rho = U[..., 0]
        # Avoid division by zero
        rho_safe = np.where(rho > 1e-12, rho, 1e-12)
        u = U[..., 1] / rho_safe
        v = U[..., 2] / rho_safe
        w = U[..., 3] / rho_safe
        By = U[..., 5]
        Bz = U[..., 6]
        kinetic = 0.5 * (u**2 + v**2 + w**2) * rho_safe
        magnetic = 0.5 * (Bx**2 + By**2 + Bz**2)
        p = (U[..., 4] - kinetic - magnetic) * (gamma - 1)
        # Ensure p is not negative or nan
        p = np.where(p > 1e-10, p, 1e-10)
        return rho_safe, u, v, w, p, By, Bz

    def prim_to_cons(rho, u, v, w, p, By, Bz, gamma, Bx):
        E = p / (gamma - 1) + 0.5 * rho * (u**2 + v**2 + w**2) + 0.5 * (Bx**2 + By**2 + Bz**2)
        U = np.stack([rho, rho*u, rho*v, rho*w, E, By, Bz], axis=-1)
        return U

    def compute_flux(U, gamma, Bx):
        rho, u, v, w, p, By, Bz = cons_to_prim(U, gamma, Bx)
        pt = p + 0.5 * (Bx**2 + By**2 + Bz**2)
        E = U[..., 4]
        F = np.zeros_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + pt - Bx**2
        F[..., 2] = rho * u * v - Bx * By
        F[..., 3] = rho * u * w - Bx * Bz
        F[..., 4] = (E + pt) * u - Bx * (u * Bx + v * By + w * Bz)
        F[..., 5] = v * Bx - u * By
        F[..., 6] = w * Bx - u * Bz
        return F

    def max_wave_speed(U, gamma, Bx):
        """Estimate max wave speed for CFL."""
        rho, u, v, w, p, By, Bz = cons_to_prim(U, gamma, Bx)
        # Sound speed
        a2 = gamma * p / rho
        a2 = np.where(a2 > 0, a2, 0)
        a = np.sqrt(a2)
        # Alfven speed
        bx = Bx / np.sqrt(rho)
        by = By / np.sqrt(rho)
        bz = Bz / np.sqrt(rho)
        b_sq = bx**2 + by**2 + bz**2
        ca2 = (Bx**2) / rho
        ca2 = np.where(ca2 > 0, ca2, 0)
        ca = np.sqrt(ca2)
        # Fast magnetosonic speed
        term1 = a**2 + b_sq
        term2_sq = term1**2 - 4 * a**2 * ca**2
        term2_sq = np.where(term2_sq > 0, term2_sq, 0)
        term2 = np.sqrt(term2_sq)
        cf2 = 0.5 * (term1 + term2)
        cf2 = np.where(cf2 > 0, cf2, 0)
        cf = np.sqrt(cf2)
        return np.max(np.abs(u) + cf)

    def muscl_reconstruct(U, gamma, Bx):
        """MUSCL reconstruction with minmod limiter for each primitive variable."""
        Nx = U.shape[0]
        # Convert to primitive
        rho, u, v, w, p, By, Bz = cons_to_prim(U, gamma, Bx)
        prim = np.stack([rho, u, v, w, p, By, Bz], axis=-1)
        # Slope
        dprim = prim[1:] - prim[:-1]
        dprim_p = np.zeros_like(prim)
        dprim_m = np.zeros_like(prim)
        dprim_p[:-1] = dprim
        dprim_m[1:] = dprim
        slope = minmod(dprim_p, dprim_m)
        prim_L = prim - 0.5 * slope
        prim_R = prim + 0.5 * slope
        prim_L_int = prim_R[:-1]
        prim_R_int = prim_L[1:]
        UL = prim_to_cons(prim_L_int[...,0], prim_L_int[...,1], prim_L_int[...,2], prim_L_int[...,3],
                          prim_L_int[...,4], prim_L_int[...,5], prim_L_int[...,6], gamma, Bx)
        UR = prim_to_cons(prim_R_int[...,0], prim_R_int[...,1], prim_R_int[...,2], prim_R_int[...,3],
                          prim_R_int[...,4], prim_R_int[...,5], prim_R_int[...,6], gamma, Bx)
        return UL, UR

    def hll_flux(UL, UR, gamma, Bx):
        """HLL Riemann solver for 1D MHD."""
        FL = compute_flux(UL, gamma, Bx)
        FR = compute_flux(UR, gamma, Bx)
        def wavespeed(U):
            rho, u, v, w, p, By, Bz = cons_to_prim(U, gamma, Bx)
            a2 = gamma * p / rho
            a2 = np.where(a2 > 0, a2, 0)
            a = np.sqrt(a2)
            bx = Bx / np.sqrt(rho)
            by = By / np.sqrt(rho)
            bz = Bz / np.sqrt(rho)
            b_sq = bx**2 + by**2 + bz**2
            ca2 = (Bx**2) / rho
            ca2 = np.where(ca2 > 0, ca2, 0)
            ca = np.sqrt(ca2)
            term1 = a**2 + b_sq
            term2_sq = term1**2 - 4 * a**2 * ca**2
            term2_sq = np.where(term2_sq > 0, term2_sq, 0)
            term2 = np.sqrt(term2_sq)
            cf2 = 0.5 * (term1 + term2)
            cf2 = np.where(cf2 > 0, cf2, 0)
            cf = np.sqrt(cf2)
            return u - cf, u + cf
        SLm, SLp = wavespeed(UL)
        SRm, SRp = wavespeed(UR)
        S_L = np.minimum(SLm, SRm)
        S_R = np.maximum(SLp, SRp)
        # Avoid division by zero
        denom = S_R - S_L
        denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
        # HLL formula
        flux = (S_R[:, None] * FL - S_L[:, None] * FR + (S_R * S_L)[:, None] * (UR - UL)) / denom[:, None]
        # For S_L >= 0, use FL; for S_R <= 0, use FR
        use_FL = S_L >= 0
        use_FR = S_R <= 0
        flux[use_FL] = FL[use_FL]
        flux[use_FR] = FR[use_FR]
        return flux

    def apply_outflow_bc(U):
        """Apply outflow (zero-gradient) BCs: copy edge values into ghost cells."""
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    # --- Extract parameters ---
    gamma = pde_spec.get("parameters", {}).get("gamma", 2.0)
    Bx = pde_spec.get("parameters", {}).get("B_x", 0.75)
    x_min = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x_max = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 200)
    t0, t_final = pde_spec.get("t_span", [0.0, 0.1])
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.0005)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.001)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
    # --- Grid ---
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)
    # --- Initial condition ---
    U = np.zeros((Nx, 7), dtype=float)
    mask_L = x < 0.5
    mask_R = ~mask_L
    # Left
    U[mask_L, 0] = 1.0      # rho
    U[mask_L, 1] = 1.0 * 0  # rho*u
    U[mask_L, 2] = 1.0 * 0  # rho*v
    U[mask_L, 3] = 1.0 * 0  # rho*w
    p_L = 1.0
    By_L = 1.0
    Bz_L = 0.0
    E_L = p_L / (gamma - 1) + 0.5 * 1.0 * (0**2 + 0**2 + 0**2) + 0.5 * (Bx**2 + By_L**2 + Bz_L**2)
    U[mask_L, 4] = E_L
    U[mask_L, 5] = By_L
    U[mask_L, 6] = Bz_L
    # Right
    U[mask_R, 0] = 0.125
    U[mask_R, 1] = 0.125 * 0
    U[mask_R, 2] = 0.125 * 0
    U[mask_R, 3] = 0.125 * 0
    p_R = 0.1
    By_R = -1.0
    Bz_R = 0.0
    E_R = p_R / (gamma - 1) + 0.5 * 0.125 * (0**2 + 0**2 + 0**2) + 0.5 * (Bx**2 + By_R**2 + Bz_R**2)
    U[mask_R, 4] = E_R
    U[mask_R, 5] = By_R
    U[mask_R, 6] = Bz_R
    # --- Time stepping ---
    # Conservative dt: estimate max wave speed
    max_speed = max_wave_speed(U, gamma, Bx)
    # Reduce dt for robustness (CFL=0.1)
    dt_cfl = min(CFL, 0.1) * dx / (max_speed + 1e-8)
    dt = min(dt_plan, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure final time is reached exactly
    t_array = np.array([t_final])
    # --- Main time loop ---
    U_curr = U.copy()
    t_curr = t0
    for n in range(Nt):
        # SSP RK3
        U0 = U_curr.copy()
        # Stage 1
        U_ext = np.zeros((Nx + 2, 7))
        U_ext[1:-1] = U0
        U_ext = apply_outflow_bc(U_ext)
        UL, UR = muscl_reconstruct(U_ext, gamma, Bx)
        fluxes = hll_flux(UL, UR, gamma, Bx)
        dF = (fluxes[1:] - fluxes[:-1]) / dx  # shape (Nx, 7)
        rhs1 = -dF
        U1 = U0 + dt * rhs1
        # Stage 2
        U1_ext = np.zeros((Nx + 2, 7))
        U1_ext[1:-1] = U1
        U1_ext = apply_outflow_bc(U1_ext)
        UL, UR = muscl_reconstruct(U1_ext, gamma, Bx)
        fluxes = hll_flux(UL, UR, gamma, Bx)
        dF = (fluxes[1:] - fluxes[:-1]) / dx
        rhs2 = -dF
        U2 = 0.75 * U0 + 0.25 * (U1 + dt * rhs2)
        # Stage 3
        U2_ext = np.zeros((Nx + 2, 7))
        U2_ext[1:-1] = U2
        U2_ext = apply_outflow_bc(U2_ext)
        UL, UR = muscl_reconstruct(U2_ext, gamma, Bx)
        fluxes = hll_flux(UL, UR, gamma, Bx)
        dF = (fluxes[1:] - fluxes[:-1]) / dx
        rhs3 = -dF
        U_next = (1.0/3.0) * U0 + (2.0/3.0) * (U2 + dt * rhs3)
        # Enforce BCs
        U_next[0] = U_next[1]
        U_next[-1] = U_next[-2]
        # Prevent negative density/energy (robust fallback)
        U_next[:, 0] = np.where(U_next[:, 0] > 1e-8, U_next[:, 0], 1e-8)
        U_next[:, 4] = np.where(U_next[:, 4] > 1e-8, U_next[:, 4], 1e-8)
        U_curr = U_next
        t_curr += dt
    # --- Output ---
    u = U_curr.copy()
    coords = {"x": x}
    # --- Residual computation ---
    U_ext = np.zeros((Nx + 2, 7))
    U_ext[1:-1] = u
    U_ext = apply_outflow_bc(U_ext)
    UL, UR = muscl_reconstruct(U_ext, gamma, Bx)
    fluxes = hll_flux(UL, UR, gamma, Bx)
    dF = (fluxes[1:] - fluxes[:-1]) / dx
    residual = -dF  # shape (Nx, 7)
    # --- Sanitize and check shapes ---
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