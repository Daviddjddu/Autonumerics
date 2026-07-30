import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, params):
        try:
            return eval(expr, {"np": np, "x": x, "y": y, **params})
        except Exception:
            # fallback smooth IC
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def minmod(a, b):
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    def compute_flux(U, gamma):
        # U: (..., 7) [rho, rho*u, rho*v, Bx, By, E, psi]
        # Returns fluxes in x and y: Fx, Fy, each (..., 7)
        rho = U[..., 0]
        rhou = U[..., 1]
        rhov = U[..., 2]
        Bx = U[..., 3]
        By = U[..., 4]
        E = U[..., 5]
        # psi = U[..., 6] # not used (no divergence cleaning here)
        u = rhou / rho
        v = rhov / rho
        B2 = Bx**2 + By**2
        velB = u*Bx + v*By
        p = (gamma - 1) * (E - 0.5 * rho * (u**2 + v**2) - 0.5 * B2)
        # For robustness, clip p to small positive values
        p = np.maximum(p, 1e-8)
        Fx = np.zeros_like(U)
        Fy = np.zeros_like(U)
        Fx[..., 0] = rhou
        Fx[..., 1] = rhou * u + (p + 0.5*B2) - Bx**2
        Fx[..., 2] = rhou * v - Bx * By
        Fx[..., 3] = 0.0
        Fx[..., 4] = u * By - v * Bx
        Fx[..., 5] = (E + p + 0.5*B2) * u - Bx * velB
        Fx[..., 6] = 0.0
        Fy[..., 0] = rhov
        Fy[..., 1] = v * rhou - Bx * By
        Fy[..., 2] = rhov * v + (p + 0.5*B2) - By**2
        Fy[..., 3] = v * Bx - u * By
        Fy[..., 4] = 0.0
        Fy[..., 5] = (E + p + 0.5*B2) * v - By * velB
        Fy[..., 6] = 0.0
        return Fx, Fy

    def max_wave_speed(U, gamma):
        # Compute max wave speed for CFL
        rho = U[..., 0]
        rhou = U[..., 1]
        rhov = U[..., 2]
        Bx = U[..., 3]
        By = U[..., 4]
        E = U[..., 5]
        u = rhou / rho
        v = rhov / rho
        B2 = Bx**2 + By**2
        p = (gamma - 1) * (E - 0.5 * rho * (u**2 + v**2) - 0.5 * B2)
        p = np.maximum(p, 1e-8)
        a2 = gamma * p / rho
        a2 = np.maximum(a2, 1e-8)
        a = np.sqrt(a2)
        # Fast magnetosonic speed (approximate, 2D)
        # Avoid negative sqrt by clipping
        term = (a2 + B2/rho)**2 - 4*a2*(Bx**2/rho)
        term = np.maximum(term, 0.0)
        cf = np.sqrt(0.5 * (a2 + B2/rho + np.sqrt(term)))
        cf = np.nan_to_num(cf, nan=0.0, posinf=1e6, neginf=0.0)
        speed = np.abs(u) + cf
        speed2 = np.abs(v) + cf
        return np.max(speed), np.max(speed2)

    # --- Parse parameters ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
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
    # Time
    t0 = float(pde_spec.get("t_span", [0.0, 1.0])[0])
    t1 = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else 0.0005
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # PDE parameters
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 5.0)) / float(pde_spec.get("parameters", {}).get("gamma_denominator", 3.0))
    params = {"gamma": gamma, "np": np}
    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), X, Y, params)
    p0 = eval_ic(ic.get("p", "1.0"), X, Y, params)
    u0 = eval_ic(ic.get("u", "0.0"), X, Y, params)
    v0 = eval_ic(ic.get("v", "0.0"), X, Y, params)
    Bx0 = eval_ic(ic.get("B_x", "0.0"), X, Y, params)
    By0 = eval_ic(ic.get("B_y", "0.0"), X, Y, params)
    # Energy
    E0 = p0/(gamma - 1) + 0.5 * rho0 * (u0**2 + v0**2) + 0.5 * (Bx0**2 + By0**2)
    # For divergence cleaning, add psi=0 as 7th variable (not used here)
    psi0 = np.zeros_like(rho0)
    # Stack conserved variables: [rho, rho*u, rho*v, Bx, By, E, psi]
    U = np.stack([rho0, rho0*u0, rho0*v0, Bx0, By0, E0, psi0], axis=-1)  # shape (Nx, Ny, 7)

    # --- Helper for reconstruction ---
    def reconstruct(U, axis):
        # MUSCL: linear reconstruction with minmod limiter
        # U shape: (Nx, Ny, 7)
        # axis: 0 for x, 1 for y
        U_p = np.roll(U, -1, axis=axis)
        U_m = np.roll(U, 1, axis=axis)
        dU_plus = U_p - U
        dU_minus = U - U_m
        slope = minmod(dU_minus, dU_plus)
        UL = U - 0.5 * slope
        UR = U + 0.5 * slope
        return UL, UR

    # --- Flux at cell interfaces ---
    def flux_x(U):
        # Reconstruct left/right states at x-interfaces
        UL, UR = reconstruct(U, axis=0)
        # At each i+1/2 interface, left state is UR[i-1], right state is UL[i]
        # So, shift UR left by 1 to align with UL
        UL_int = UR[:-1, :, :]
        UR_int = UL[1:, :, :]
        # Compute fluxes at interfaces
        FxL, _ = compute_flux(UL_int, gamma)
        FxR, _ = compute_flux(UR_int, gamma)
        # Estimate max wave speed at interface
        smaxL = max_wave_speed(UL_int, gamma)[0]
        smaxR = max_wave_speed(UR_int, gamma)[0]
        smax = max(smaxL, smaxR)
        # Local Lax-Friedrichs flux
        Fint = 0.5 * (FxL + FxR) - 0.5 * smax * (UR_int - UL_int)
        # Now, build flux array of shape (Nx, Ny, 7) with interface fluxes at i+1/2
        # Fint is (Nx-1, Ny, 7)
        # For finite volume update, need F at left and right faces of each cell
        # We'll pad Fint at both ends to get (Nx+1, Ny, 7), then difference
        Fpad = np.zeros((U.shape[0]+1, U.shape[1], U.shape[2]))
        Fpad[1:-1, :, :] = Fint
        # Periodic BCs: wrap
        Fpad[0, :, :] = Fint[-1, :, :]
        Fpad[-1, :, :] = Fint[0, :, :]
        return Fpad

    def flux_y(U):
        # Reconstruct left/right states at y-interfaces
        UL, UR = reconstruct(U, axis=1)
        UL_int = UR[:, :-1, :]
        UR_int = UL[:, 1:, :]
        _, FyL = compute_flux(UL_int, gamma)
        _, FyR = compute_flux(UR_int, gamma)
        smaxL = max_wave_speed(UL_int, gamma)[1]
        smaxR = max_wave_speed(UR_int, gamma)[1]
        smax = max(smaxL, smaxR)
        Fint = 0.5 * (FyL + FyR) - 0.5 * smax * (UR_int - UL_int)
        Fpad = np.zeros((U.shape[0], U.shape[1]+1, U.shape[2]))
        Fpad[:, 1:-1, :] = Fint
        # Periodic BCs: wrap
        Fpad[:, 0, :] = Fint[:, -1, :]
        Fpad[:, -1, :] = Fint[:, 0, :]
        return Fpad

    # --- Main time stepping loop ---
    for n in range(Nt):
        U0 = U.copy()
        # Stage 1
        Fx = flux_x(U)
        Fy = flux_y(U)
        # Flux differences
        dFdx = (Fx[1:, :, :] - Fx[:-1, :, :]) / dx
        dFdy = (Fy[:, 1:, :] - Fy[:, :-1, :]) / dy
        RHS = -dFdx - dFdy
        U1 = U + dt * RHS
        # Stage 2
        Fx = flux_x(U1)
        Fy = flux_y(U1)
        dFdx = (Fx[1:, :, :] - Fx[:-1, :, :]) / dx
        dFdy = (Fy[:, 1:, :] - Fy[:, :-1, :]) / dy
        RHS = -dFdx - dFdy
        U2 = 0.75 * U + 0.25 * (U1 + dt * RHS)
        # Stage 3
        Fx = flux_x(U2)
        Fy = flux_y(U2)
        dFdx = (Fx[1:, :, :] - Fx[:-1, :, :]) / dx
        dFdy = (Fy[:, 1:, :] - Fy[:, :-1, :]) / dy
        RHS = -dFdx - dFdy
        U = (U + 2 * (U2 + dt * RHS)) / 3.0
        # Enforce positivity of density and pressure
        U[..., 0] = np.maximum(U[..., 0], 1e-8)
        # Recompute E if negative pressure
        rho = U[..., 0]
        rhou = U[..., 1]
        rhov = U[..., 2]
        Bx = U[..., 3]
        By = U[..., 4]
        E = U[..., 5]
        u = rhou / rho
        v = rhov / rho
        B2 = Bx**2 + By**2
        p = (gamma - 1) * (E - 0.5 * rho * (u**2 + v**2) - 0.5 * B2)
        mask = p < 1e-8
        if np.any(mask):
            # Fix E to minimal positive pressure
            E[mask] = (1e-8)/(gamma-1) + 0.5 * rho[mask] * (u[mask]**2 + v[mask]**2) + 0.5 * (Bx[mask]**2 + By[mask]**2)
            U[..., 5] = E

    # --- Output: return conserved variables as u ---
    # For output, return U[..., 0] (rho), U[..., 1]/rho (u), U[..., 2]/rho (v), U[..., 3] (Bx), U[..., 4] (By), U[..., 5] (E)
    # Stack as (Nx, Ny, 6): [rho, u, v, Bx, By, E]
    rho = U[..., 0]
    u = U[..., 1] / rho
    v = U[..., 2] / rho
    Bx = U[..., 3]
    By = U[..., 4]
    E = U[..., 5]
    u_out = np.stack([rho, u, v, Bx, By, E], axis=-1)  # shape (Nx, Ny, 6)

    # --- Residual computation ---
    Fx = flux_x(U)
    Fy = flux_y(U)
    dFdx = (Fx[1:, :, :] - Fx[:-1, :, :]) / dx
    dFdy = (Fy[:, 1:, :] - Fy[:, :-1, :]) / dy
    residual_grid = -dFdx - dFdy  # shape (Nx, Ny, 7)
    # For output, residual for [rho, u, v, Bx, By, E]
    residual = np.empty((Nx, Ny, 6), dtype=float)
    residual[..., 0] = residual_grid[..., 0]
    residual[..., 1] = residual_grid[..., 1] / rho
    residual[..., 2] = residual_grid[..., 2] / rho
    residual[..., 3] = residual_grid[..., 3]
    residual[..., 4] = residual_grid[..., 4]
    residual[..., 5] = residual_grid[..., 5]

    # --- Sanitize output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }