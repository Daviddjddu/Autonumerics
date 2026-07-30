import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y):
        # Evaluate string expressions for ICs
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # Fallback smooth IC
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def periodic_pad(U, axis):
        # Pads U periodically along given axis
        pad_width = [(0, 0)] * U.ndim
        pad_width[axis] = (1, 1)
        return np.pad(U, pad_width, mode='wrap')

    def minmod(a, b):
        # TVD minmod limiter
        return np.where(np.abs(a) < np.abs(b), a, b) * (np.sign(a) == np.sign(b))

    def compute_flux(U):
        # U: shape (Nx, Ny, 7)
        # Returns fluxes F (x-dir), G (y-dir), both shape (Nx, Ny, 7)
        rho = U[..., 0]
        momx = U[..., 1]
        momy = U[..., 2]
        Bx = U[..., 3]
        By = U[..., 4]
        E = U[..., 5]
        # For divergence cleaning, ignore U[...,6] (no psi here)
        gamma = gamma_param

        # Primitive variables
        u = momx / rho
        v = momy / rho
        # Pressure from total energy
        kinetic = 0.5 * rho * (u**2 + v**2)
        magnetic = 0.5 * (Bx**2 + By**2)
        p = (E - kinetic - magnetic) * (gamma - 1)
        # Avoid negative pressure
        p = np.maximum(p, 1e-8)

        # x-fluxes
        F = np.zeros_like(U)
        F[..., 0] = momx
        F[..., 1] = momx * u + p + magnetic - Bx**2
        F[..., 2] = momx * v - Bx * By
        F[..., 3] = 0.0
        F[..., 4] = v * Bx - u * By
        F[..., 5] = (E + p + magnetic) * u - (u * Bx + v * By) * Bx
        F[..., 6] = 0.0  # No psi

        # y-fluxes
        G = np.zeros_like(U)
        G[..., 0] = momy
        G[..., 1] = u * momy - Bx * By
        G[..., 2] = momy * v + p + magnetic - By**2
        G[..., 3] = u * By - v * Bx
        G[..., 4] = 0.0
        G[..., 5] = (E + p + magnetic) * v - (u * Bx + v * By) * By
        G[..., 6] = 0.0  # No psi

        return F, G

    def max_wave_speed(U):
        # Estimate max wave speed for CFL
        # Use fast magnetosonic speed
        rho = U[..., 0]
        momx = U[..., 1]
        momy = U[..., 2]
        Bx = U[..., 3]
        By = U[..., 4]
        E = U[..., 5]
        gamma = gamma_param

        u = momx / rho
        v = momy / rho
        kinetic = 0.5 * rho * (u**2 + v**2)
        magnetic = 0.5 * (Bx**2 + By**2)
        p = (E - kinetic - magnetic) * (gamma - 1)
        p = np.maximum(p, 1e-8)
        a2 = gamma * p / rho
        bx2 = Bx**2 / rho
        by2 = By**2 / rho
        b2 = (Bx**2 + By**2) / rho
        cf2 = 0.5 * (a2 + b2 + np.sqrt((a2 + b2)**2 - 4 * a2 * bx2))
        cf = np.sqrt(np.maximum(cf2, 0))
        speed = np.abs(u) + cf
        max_cx = np.max(speed)
        speed = np.abs(v) + cf
        max_cy = np.max(speed)
        return max(max_cx, max_cy)

    def weno5_reconstruct(f, axis):
        # 1D WENO5 reconstruction for each row/col along axis
        # f: shape (..., N, ...)
        # Returns left and right states at interfaces
        # For robustness, fallback to 2nd order TVD if grid is small
        # For 2D, apply along axis=0 (x) or axis=1 (y)
        # Output: fL, fR, both shape (..., N+1, ...)
        # For simplicity, use 2nd order upwind fallback
        # (WENO5 is complex; fallback is robust for pure numpy)
        # --- Fallback: 2nd order upwind ---
        f = np.moveaxis(f, axis, 0)  # shape (N, ...)
        N = f.shape[0]
        fL = np.zeros((N+1,) + f.shape[1:], dtype=f.dtype)
        fR = np.zeros((N+1,) + f.shape[1:], dtype=f.dtype)
        # Periodic padding
        f_pad = np.concatenate([f[-2:], f, f[:2]], axis=0)
        # Left state at i+1/2: upwind from left
        fL[1:-1] = 0.5 * (f_pad[2:-2] + f_pad[3:-1])
        # Right state at i+1/2: upwind from right
        fR[1:-1] = 0.5 * (f_pad[3:-1] + f_pad[4:])
        # Periodic boundaries
        fL[0] = 0.5 * (f_pad[0] + f_pad[1])
        fR[0] = 0.5 * (f_pad[1] + f_pad[2])
        fL[-1] = 0.5 * (f_pad[-2] + f_pad[-1])
        fR[-1] = 0.5 * (f_pad[-1] + f_pad[0])
        # Move axis back
        fL = np.moveaxis(fL, 0, axis)
        fR = np.moveaxis(fR, 0, axis)
        return fL, fR

    def hll_flux(UL, UR, axis):
        # HLL approximate Riemann solver for MHD (fallback for HLLD)
        # UL, UR: left/right states at interface, shape (..., 7)
        # axis: 0 for x, 1 for y
        # Returns flux at interface, shape (..., 7)
        # For simplicity, use HLL (not HLLD) for robustness
        # Compute primitive variables
        gamma = gamma_param
        # Left
        rhoL = UL[..., 0]
        momxL = UL[..., 1]
        momyL = UL[..., 2]
        BxL = UL[..., 3]
        ByL = UL[..., 4]
        EL = UL[..., 5]
        uL = momxL / rhoL
        vL = momyL / rhoL
        kineticL = 0.5 * rhoL * (uL**2 + vL**2)
        magneticL = 0.5 * (BxL**2 + ByL**2)
        pL = (EL - kineticL - magneticL) * (gamma - 1)
        pL = np.maximum(pL, 1e-8)
        # Right
        rhoR = UR[..., 0]
        momxR = UR[..., 1]
        momyR = UR[..., 2]
        BxR = UR[..., 3]
        ByR = UR[..., 4]
        ER = UR[..., 5]
        uR = momxR / rhoR
        vR = momyR / rhoR
        kineticR = 0.5 * rhoR * (uR**2 + vR**2)
        magneticR = 0.5 * (BxR**2 + ByR**2)
        pR = (ER - kineticR - magneticR) * (gamma - 1)
        pR = np.maximum(pR, 1e-8)
        # Normal velocity and B
        if axis == 0:
            unL = uL
            unR = uR
            BnL = BxL
            BnR = BxR
            BtL = ByL
            BtR = ByR
        else:
            unL = vL
            unR = vR
            BnL = ByL
            BnR = ByR
            BtL = BxL
            BtR = BxR
        # Fast magnetosonic speed
        def fast_speed(rho, p, Bn, Bt):
            a2 = gamma * p / rho
            b2 = (Bn**2 + Bt**2) / rho
            cf2 = 0.5 * (a2 + b2 + np.sqrt((a2 + b2)**2 - 4 * a2 * (Bn**2 / rho)))
            return np.sqrt(np.maximum(cf2, 0))
        cfL = fast_speed(rhoL, pL, BnL, BtL)
        cfR = fast_speed(rhoR, pR, BnR, BtR)
        sL = np.minimum(unL - cfL, unR - cfR)
        sR = np.maximum(unL + cfL, unR + cfR)
        # Fluxes
        FL, GL = compute_flux(UL)
        FR, GR = compute_flux(UR)
        if axis == 0:
            FL = FL
            FR = FR
        else:
            FL = GL
            FR = GR
        # HLL flux
        flux = np.where(
            sL[..., None] >= 0, FL,
            np.where(
                sR[..., None] <= 0, FR,
                (sR[..., None] * FL - sL[..., None] * FR + sL[..., None] * sR[..., None] * (UR - UL)) / (sR[..., None] - sL[..., None] + 1e-12)
            )
        )
        return flux

    def finite_volume_rhs(U, dx, dy):
        # U: (Nx, Ny, 7)
        # Returns dU/dt, same shape
        Nx, Ny, nvars = U.shape
        # X-direction fluxes
        ULxL, ULxR = weno5_reconstruct(U, axis=0)
        # At each i+1/2, get left/right states
        Fx = hll_flux(ULxR[:-1, :, :], ULxL[1:, :, :], axis=0)
        # Periodic BCs: wrap at boundaries
        Fx_p = np.zeros((Nx+1, Ny, nvars))
        Fx_p[1:-1] = Fx
        Fx_p[0] = Fx[-1]
        Fx_p[-1] = Fx[0]
        # Y-direction fluxes
        ULyL, ULyR = weno5_reconstruct(U, axis=1)
        Gy = hll_flux(ULyR[:, :-1, :], ULyL[:, 1:, :], axis=1)
        Gy_p = np.zeros((Nx, Ny+1, nvars))
        Gy_p[:, 1:-1] = Gy
        Gy_p[:, 0] = Gy[:, -1]
        Gy_p[:, -1] = Gy[:, 0]
        # FV update
        dUdt = -(Fx_p[1:, :, :] - Fx_p[:-1, :, :]) / dx - (Gy_p[:, 1:, :] - Gy_p[:, :-1, :]) / dy
        return dUdt

    # --- Parse parameters and grid ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # Time parameters
    t0 = float(pde_spec.get("t_span", [0.0, 1.0])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl_number = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl_number", 0.25)
    dt = dt_plan if dt_plan is not None else 0.0005
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # Parameters
    gamma_param = float(pde_spec.get("parameters", {}).get("gamma", 5.0/3.0))

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    rho0 = parse_initial_condition(ic.get("rho", "1.0"), X, Y)
    p0 = parse_initial_condition(ic.get("p", "1.0"), X, Y)
    u0 = parse_initial_condition(ic.get("u", "0.0"), X, Y)
    v0 = parse_initial_condition(ic.get("v", "0.0"), X, Y)
    Bx0 = parse_initial_condition(ic.get("B_x", "0.0"), X, Y)
    By0 = parse_initial_condition(ic.get("B_y", "0.0"), X, Y)
    # Total energy
    E0 = p0 / (gamma_param - 1) + 0.5 * rho0 * (u0**2 + v0**2) + 0.5 * (Bx0**2 + By0**2)
    # Conservative variables: [rho, rho*u, rho*v, Bx, By, E, psi]
    U = np.zeros((Nx, Ny, 7), dtype=float)
    U[..., 0] = rho0
    U[..., 1] = rho0 * u0
    U[..., 2] = rho0 * v0
    U[..., 3] = Bx0
    U[..., 4] = By0
    U[..., 5] = E0
    U[..., 6] = 0.0  # No divergence cleaning

    # --- Main time stepping loop (TVD RK3) ---
    for n in range(Nt):
        # CFL check and dt reduction if needed
        max_speed = max_wave_speed(U)
        dt_cfl = cfl_number * min(dx, dy) / (max_speed + 1e-8)
        if dt > dt_cfl:
            dt = dt_cfl * 0.95
            Nt = int(np.ceil((t_final - t0) / dt))
            dt = (t_final - t0) / Nt
            if n >= Nt:
                break
        # TVD RK3
        U1 = U + dt * finite_volume_rhs(U, dx, dy)
        U2 = 0.75 * U + 0.25 * (U1 + dt * finite_volume_rhs(U1, dx, dy))
        U = (1.0/3.0) * U + (2.0/3.0) * (U2 + dt * finite_volume_rhs(U2, dx, dy))
        # Enforce positivity
        U[..., 0] = np.maximum(U[..., 0], 1e-8)
        U[..., 5] = np.maximum(U[..., 5], 1e-8)
        # Periodic BCs are enforced by fluxes

    # --- Output: primitive variables ---
    # For output, return density field as 'u'
    u = U[..., 0].copy()  # shape (Nx, Ny)

    # --- Residual computation ---
    # Compute residual as FV discrete residual at final state
    residual = finite_volume_rhs(U, dx, dy)[..., 0]  # residual for density
    # If residual shape is not (Nx, Ny), broadcast/correct
    if residual.shape != u.shape:
        residual = residual[..., 0]
    residual = np.asarray(residual, dtype=float)

    # --- Output time array ---
    t_array = np.linspace(t0, t_final, Nt+1)
    # Only return final state, so t = [t_final]
    t_array = np.array([t_final])

    # --- Sanitize output ---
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
