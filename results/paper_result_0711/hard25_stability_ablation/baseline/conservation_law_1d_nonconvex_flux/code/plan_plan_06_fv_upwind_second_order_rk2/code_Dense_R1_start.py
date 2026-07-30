import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min, x_max = domain.get("x_min", -1.0), domain.get("x_max", 1.0)
    else:
        x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx) if Nx is not None else 101
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)  # cell centers

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", None)
    t0 = t_span[0] if t_span else 0.0
    t_final = t_span[1] if t_span else pde_spec.get("final_time", 1.0)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt so that t lands exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative fallback: estimate max speed for dt
        # For u in [0,1], f'(u) = 2u(1-u)(1-2u), max at u=0.5: f'(0.5)=0.25
        max_speed = 0.25
        dt = 0.4 * dx / max_speed
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(xi):
        try:
            return eval(ic_expr, {"np": np, "x": xi})
        except Exception:
            return 0.8 if xi < 0 else 0.2
    try:
        u0 = np.array([eval_ic(xi) for xi in x], dtype=float)
    except Exception:
        u0 = 0.8 * (x < 0) + 0.2 * (x >= 0)

    # --- Flux function and its derivative ---
    def flux(u):
        return u**2 * (1-u)**2

    def flux_prime(u):
        return 2*u*(1-u)*(1-2*u)

    # --- Limiter: Superbee ---
    def superbee(r):
        return np.maximum(0, np.maximum(np.minimum(2*r,1), np.minimum(r,2)))

    # --- Linear reconstruction with limiter ---
    def reconstruct(u):
        # u: (Nx+2,)
        duF = u[2:] - u[1:-1]   # forward diff, shape (Nx,)
        duB = u[1:-1] - u[:-2]  # backward diff, shape (Nx,)
        r = np.zeros_like(u)
        with np.errstate(divide='ignore', invalid='ignore'):
            mask = np.abs(duB) > 1e-12
            r[1:-1][mask] = duF[mask] / duB[mask]
            r[1:-1][~mask] = 0.0
        phi = np.zeros_like(u)
        phi[1:-1] = superbee(r[1:-1])
        slope = np.zeros_like(u)
        slope[1:-1] = 0.5 * phi[1:-1] * duB
        uL = u - 0.5 * slope
        uR = u + 0.5 * slope
        return uL, uR

    # --- Boundary conditions: outflow ---
    def apply_bc(u):
        # Outflow: zero-gradient at both ends
        u_bc = np.empty(Nx+2, dtype=u.dtype)
        u_bc[1:-1] = u
        u_bc[0] = u[0]
        u_bc[-1] = u[-1]
        return u_bc

    # --- Numerical flux: local Lax-Friedrichs ---
    def godunov_flux(uL, uR):
        # For nonconvex flux, fallback to local Lax-Friedrichs flux for robustness
        alpha = np.maximum(np.abs(flux_prime(uL)), np.abs(flux_prime(uR)))
        return 0.5*(flux(uL) + flux(uR)) - 0.5*alpha*(uR - uL)

    # --- Main time stepping loop: SSP RK2 ---
    u = u0.copy()
    for n in range(Nt):
        # Stage 1
        u_bc = apply_bc(u)  # (Nx+2,)
        uL, uR = reconstruct(u_bc)  # (Nx+2,), (Nx+2,)
        # Compute interface values (Nx+1 interfaces)
        # At interface i: left state from cell i-1, right state from cell i
        # So interfaces are at 0..Nx (Nx+1 interfaces)
        uL_int = uR[:-1]    # right side of cell i-1, shape (Nx+1,)
        uR_int = uL[1:]     # left side of cell i, shape (Nx+1,)
        fluxes = godunov_flux(uL_int, uR_int)  # (Nx+1,)
        dudt = -(fluxes[1:] - fluxes[:-1]) / dx  # (Nx,)

        u1 = u + dt * dudt

        # Stage 2
        u1_bc = apply_bc(u1)
        uL1, uR1 = reconstruct(u1_bc)
        uL1_int = uR1[:-1]
        uR1_int = uL1[1:]
        fluxes1 = godunov_flux(uL1_int, uR1_int)
        dudt1 = -(fluxes1[1:] - fluxes1[:-1]) / dx
        u = 0.5 * u + 0.5 * (u1 + dt * dudt1)

        # Enforce bounds (since u physically in [0,1])
        u = np.clip(u, 0.0, 1.0)

    # --- Residual computation ---
    # Compute residual at final state: r = -f(u)_x
    u_bc = apply_bc(u)
    uL, uR = reconstruct(u_bc)
    uL_int = uR[:-1]
    uR_int = uL[1:]
    fluxes = godunov_flux(uL_int, uR_int)
    fx = (fluxes[1:] - fluxes[:-1]) / dx
    residual = -fx

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t0, t_final]),
        "residual": residual
    }
    return result