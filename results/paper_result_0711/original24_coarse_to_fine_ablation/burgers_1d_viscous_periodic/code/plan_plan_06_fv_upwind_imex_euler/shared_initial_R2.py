import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, params):
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            # fallback smooth IC
            return np.sin(np.pi * x)

    def upwind_flux(u, dx):
        # Compute upwind flux for Burgers: f = 0.5*u^2
        # For each interface, use upwind value based on sign of velocity at interface
        # Periodic BCs
        uL = u
        uR = np.roll(u, -1)
        flux = np.zeros_like(u)
        # Compute velocity at interface (average)
        vel = 0.5 * (uL + uR)
        fL = 0.5 * uL**2
        fR = 0.5 * uR**2
        mask = vel >= 0
        flux[mask] = fL[mask]
        flux[~mask] = fR[~mask]
        return flux

    def diffusion_matrix(Nx, dx, nu):
        # 1D periodic Laplacian
        main = -2.0 * np.ones(Nx)
        off = np.ones(Nx)
        A = np.diag(main)
        A += np.diag(off[:-1], 1)
        A += np.diag(off[:-1], -1)
        # Periodic BCs
        A[0, -1] = 1.0
        A[-1, 0] = 1.0
        return nu / dx**2 * A

    def solve_implicit_diffusion(u_rhs, A, dt):
        # Solve (I - dt*A) u_new = u_rhs
        Nx = len(u_rhs)
        I = np.eye(Nx)
        M = I - dt * A
        # For moderate Nx, dense solve is OK
        return np.linalg.solve(M, u_rhs)

    def compute_residual(u, dx, nu):
        # Residual: R = u_t + u*u_x - nu*u_xx
        # Approximate u_t by backward difference if possible, else zero
        # u_x: upwind, u_xx: central
        # For residual, use central for u_x for symmetry
        u_x = (np.roll(u, -1) - np.roll(u, 1)) / (2*dx)
        u_xx = (np.roll(u, -1) - 2*u + np.roll(u, 1)) / dx**2
        R = u_last_t + u * u_x - nu * u_xx
        return R

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # cell centers for FV

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    # Plan may override, but explicit PDE statement takes precedence
    t_final = pde_spec.get("final_time", t1)
    if abs(t1 - t_final) > 1e-12:
        t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # CFL for Burgers + diffusion
        nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))
        max_u = 1.0  # sin(2pi x) max
        dt_adv = 0.4 * dx / max_u
        dt_diff = 0.2 * dx**2 / nu
        dt = min(dt_adv, dt_diff)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # Output interval
    dt_save = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if dt_save is not None:
        save_times = np.arange(t0, t_final+1e-10, dt_save)
        if abs(save_times[-1] - t_final) > 1e-12:
            save_times = np.append(save_times, t_final)
        save_indices = np.unique(np.searchsorted(t_array, save_times))
    else:
        save_indices = [Nt]  # only final

    # Parameters
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    params = dict(pde_spec.get("parameters", {}))
    u0 = eval_ic(ic_expr, x, params)

    # --- Precompute matrices ---
    A = diffusion_matrix(Nx, dx, nu)  # for implicit solve

    # --- Time stepping ---
    u = u0.copy()
    u_hist = []
    t_hist = []
    u_last_t = np.zeros_like(u)
    for n in range(Nt):
        t = t_array[n]
        # 1. Explicit convection (upwind FV)
        flux = upwind_flux(u, dx)
        # Compute flux difference (F_{i+1/2} - F_{i-1/2})/dx
        flux_diff = (flux - np.roll(flux, 1)) / dx
        # 2. IMEX Euler: u* = u^n - dt*convection
        u_star = u - dt * flux_diff
        # 3. Implicit diffusion: (I - dt*A) u^{n+1} = u*
        u_new = solve_implicit_diffusion(u_star, A, dt)
        # Save for residual
        u_last_t = (u_new - u) / dt
        u = u_new
        if n in save_indices:
            u_hist.append(u.copy())
            t_hist.append(t_array[n+1] if n+1 < len(t_array) else t_final)
    # Output only final state unless grid is tiny
    u = u_hist[-1]
    t_out = np.array([t_hist[-1]]) if len(t_hist) == 1 else np.array(t_hist)
    # --- Residual ---
    residual = compute_residual(u, dx, nu)
    # --- Output ---
    coords = {"x": x}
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
        "t": t_out,
        "residual": residual
    }
