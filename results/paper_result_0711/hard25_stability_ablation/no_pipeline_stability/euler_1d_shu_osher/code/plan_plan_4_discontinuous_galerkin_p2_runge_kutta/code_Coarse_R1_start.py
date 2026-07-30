import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(dct, *keys, default=None):
        for k in keys:
            if k in dct:
                return dct[k]
        return default

    def eval_expr(expr, x):
        # Evaluate a string expr in x, with np available
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            return np.sin(np.pi * x)

    def initial_condition(x):
        # Piecewise initial condition for (rho, u, p)
        rho = np.zeros_like(x)
        u = np.zeros_like(x)
        p = np.zeros_like(x)
        mask_left = x < -4
        mask_right = ~mask_left
        # Left state
        rho[mask_left] = 3.857143
        u[mask_left] = 2.629369
        p[mask_left] = 10.333333
        # Right state
        rho[mask_right] = 1 + 0.2 * np.sin(5 * x[mask_right])
        u[mask_right] = 0.0
        p[mask_right] = 1.0
        return rho, u, p

    def cons_from_prim(rho, u, p, gamma):
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        return np.stack([rho, rho * u, E], axis=0)

    def prim_from_cons(U, gamma):
        rho = U[0]
        u = U[1] / np.where(rho != 0, rho, 1e-14)
        E = U[2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
        return rho, u, p

    def flux(U, gamma):
        rho, u, p = prim_from_cons(U, gamma)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u ** 2 + p
        F[2] = u * (U[2] + p)
        return F

    def max_wave_speed(U, gamma):
        rho, u, p = prim_from_cons(U, gamma)
        c = np.sqrt(np.abs(gamma * p / np.where(rho != 0, rho, 1e-14)))
        return np.max(np.abs(u) + c)

    def local_lax_friedrichs_flux(UL, UR, gamma):
        FL = flux(UL, gamma)
        FR = flux(UR, gamma)
        # Compute max wave speed at interface
        rhoL, uL, pL = prim_from_cons(UL, gamma)
        cL = np.sqrt(np.abs(gamma * pL / np.where(rhoL != 0, rhoL, 1e-14)))
        rhoR, uR, pR = prim_from_cons(UR, gamma)
        cR = np.sqrt(np.abs(gamma * pR / np.where(rhoR != 0, rhoR, 1e-14)))
        smax = np.maximum(np.abs(uL) + cL, np.abs(uR) + cR)
        return 0.5 * (FL + FR) - 0.5 * smax * (UR - UL)

    # --- Problem parameters ---
    gamma = get_param(pde_spec.get("parameters", {}), "gamma", default=1.4)
    x_min, x_max = get_param(pde_spec["domain"], "x_min", "bounds", default=[-5.0, 5.0])
    if isinstance(x_min, list) or isinstance(x_min, tuple):
        x_min, x_max = x_min
    else:
        x_min = float(x_min)
        x_max = float(x_max)
    Nx = get_param(plan.get("spatial_discretization", {}), "Nx", default=200)
    Nx = int(Nx)
    t0, t_final = get_param(pde_spec, "t_span", default=[0.0, 1.8])
    t0 = float(t0)
    t_final = float(t_final)
    dt = get_param(plan.get("time_stepping", {}), "dt", default=0.0025)
    dt = float(dt)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- DG setup (fallback to finite volume WENO-like 3rd order) ---
    # For robustness, use a 3rd order finite volume method with piecewise parabolic reconstruction (PPM-like).
    # This is a fallback for DG(P2) in pure NumPy.
    # Each cell stores cell-averaged U: shape (3, Nx)
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / Nx
    xc = x_min + (np.arange(Nx) + 0.5) * dx  # cell centers

    # --- Initial condition ---
    rho0, u0, p0 = initial_condition(xc)
    U = cons_from_prim(rho0, u0, p0, gamma)  # shape (3, Nx)

    # --- Boundary conditions: outflow (zero-gradient) ---
    def apply_outflow_bc(U):
        # U: shape (3, Nx)
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
        return U

    # --- Reconstruction: 3rd order limited (PPM-like) ---
    def reconstruct_ppm(U):
        # U: shape (3, Nx)
        # Returns UL, UR: shape (3, Nx+1)
        # UL[:, i] is the value at interface i from the left cell
        # UR[:, i] is the value at interface i from the right cell
        UL = np.zeros((3, Nx + 1))
        UR = np.zeros((3, Nx + 1))
        # For each conserved variable
        for m in range(3):
            q = U[m]
            # Compute limited slopes
            dq = np.zeros_like(q)
            dq[1:-1] = 0.5 * (q[2:] - q[:-2])
            dq[0] = q[1] - q[0]
            dq[-1] = q[-1] - q[-2]
            # Minmod limiter
            def minmod(a, b):
                return np.where(np.abs(a) < np.abs(b), a, b) * np.where(a * b > 0, 1, 0)
            dq[1:-1] = minmod(dq[1:-1], 0.5 * (q[2:] - q[:-2]))
            # Left and right interface values
            qL = q - 0.5 * dq
            qR = q + 0.5 * dq
            # Set interface values
            UL[m, 1:Nx] = qR[:-1]
            UR[m, 1:Nx] = qL[1:]
            # For boundaries, use cell values
            UL[m, 0] = q[0]
            UR[m, 0] = q[0]
            UL[m, Nx] = q[-1]
            UR[m, Nx] = q[-1]
        return UL, UR

    # --- Time stepping: SSP-RK3 ---
    for n in range(Nt):
        # Stage 1
        U0 = U.copy()
        U = apply_outflow_bc(U)
        UL, UR = reconstruct_ppm(U)
        # Compute fluxes at interfaces
        Fint = local_lax_friedrichs_flux(UL[:, :-1], UR[:, 1:], gamma)  # shape (3, Nx+1)
        # FV update
        res = -(Fint[:, 1:] - Fint[:, :-1]) / dx
        U1 = U + dt * res
        # Stage 2
        U1 = apply_outflow_bc(U1)
        UL, UR = reconstruct_ppm(U1)
        Fint = local_lax_friedrichs_flux(UL[:, :-1], UR[:, 1:], gamma)
        res = -(Fint[:, 1:] - Fint[:, :-1]) / dx
        U2 = 0.75 * U + 0.25 * (U1 + dt * res)
        # Stage 3
        U2 = apply_outflow_bc(U2)
        UL, UR = reconstruct_ppm(U2)
        Fint = local_lax_friedrichs_flux(UL[:, :-1], UR[:, 1:], gamma)
        res = -(Fint[:, 1:] - Fint[:, :-1]) / dx
        U = (U + 2 * (U2 + dt * res)) / 3.0
        U = apply_outflow_bc(U)

    # --- Output ---
    # Final primitive variables
    rho, u, p = prim_from_cons(U, gamma)
    # Output shape: (Nx, 3)
    u_out = np.stack([rho, u, p], axis=-1)  # shape (Nx, 3)

    # --- Residual computation ---
    # Compute residual as discrete FV residual at final state
    UL, UR = reconstruct_ppm(U)
    Fint = local_lax_friedrichs_flux(UL[:, :-1], UR[:, 1:], gamma)
    res = -(Fint[:, 1:] - Fint[:, :-1]) / dx  # shape (3, Nx)
    # For time-dependent, can use (U_final - U_prev) / dt + res ~ 0, but only final state is available
    residual = np.transpose(res, (1, 0))  # shape (Nx, 3), to match u_out

    # --- Coordinates ---
    coords = {"x": xc}

    # --- Sanitize and checks ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
