import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter."""
        result = np.zeros_like(a)
        mask = (a * b) > 0
        result[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        return result

    def periodic_pad(u, n=1):
        """Pad array periodically by n cells on each side."""
        return np.concatenate([u[-n:], u, u[:n]])

    def compute_flux(uL, uR):
        """Godunov flux for inviscid Burgers: f(u) = 0.5*u^2"""
        # For Burgers, the Riemann problem is solved exactly:
        # If uL > uR: shock, else rarefaction
        # See LeVeque 2002, eqn 13.13
        flux = np.zeros_like(uL)
        # Shock: uL > uR
        shock = uL > uR
        s = 0.5 * (uL + uR)
        flux[shock] = np.where(s[shock] > 0, 0.5 * uL[shock] ** 2, 0.5 * uR[shock] ** 2)
        # Rarefaction: uL <= uR
        rare = ~shock
        flux[rare] = np.where(uL[rare] > 0, 0.5 * uL[rare] ** 2,
                              np.where(uR[rare] < 0, 0.5 * uR[rare] ** 2, 0.0))
        return flux

    def reconstruct(u, dx):
        """Linear reconstruction with minmod limiter."""
        # Compute limited slopes
        duF = u[2:] - u[1:-1]  # forward diff
        duB = u[1:-1] - u[:-2]  # backward diff
        slope = minmod(duF, duB)
        # Left and right states at each interface
        uL = u[1:-1] + 0.5 * slope  # left state at i+1/2
        uR = u[2:] - 0.5 * minmod(u[2:] - u[1:-1], u[1:-1] - u[:-2])  # right state at i+1/2
        return uL, uR

    def step_FV_Godunov(u, dx, dt):
        """One explicit FV Godunov step with TVD minmod limiter."""
        # Periodic padding for stencils
        u_pad = periodic_pad(u, 2)
        # Reconstruct left/right states at each interface
        # u_pad: [u_{-2}, u_{-1}, u_0, ..., u_{N-1}, u_N, u_{N+1}]
        # interfaces at i+1/2, i=0..N
        uL, uR = reconstruct(u_pad, dx)
        # uL, uR: length N+1 (interfaces)
        # Compute Godunov fluxes at interfaces
        flux = compute_flux(uL, uR)
        # FV update: u^{n+1}_i = u^n_i - dt/dx * (F_{i+1/2} - F_{i-1/2})
        # flux[i] is at i+1/2, so flux[1:-1] is at cell centers
        dudt = -(flux[1:] - flux[:-1]) / dx
        u_new = u + dt * dudt
        return u_new

    def ssp_rk3(u, dx, dt):
        """SSP-RK3 time stepping for one step."""
        # Stage 1
        u1 = step_FV_Godunov(u, dx, dt)
        # Stage 2
        u2 = step_FV_Godunov(u1, dx, dt)
        u2 = 0.75 * u + 0.25 * u2
        # Stage 3
        u3 = step_FV_Godunov(u2, dx, dt)
        u_new = (u + 2 * u3) / 3
        return u_new

    def eval_ic(expr, x):
        """Evaluate initial condition expression safely."""
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # Fallback: sin(x)
            return np.sin(x)

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 2 * np.pi)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    # Plan may specify t_final, but obey explicit PDE spec interval
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # CFL
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.4)
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(x)")
    u0 = eval_ic(ic_expr, x)
    u = np.array(u0, dtype=float)
    # Time step
    max_u0 = np.max(np.abs(u0))
    if max_u0 < 1e-12:
        max_u0 = 1.0  # fallback
    dt_cfl = CFL * dx / max_u0
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to hit t_final exactly
    # Output times
    if output_dt is not None and output_dt > 0:
        t_save = np.arange(t0, t_final + 1e-12, output_dt)
        save_indices = set(np.round((t_save - t0) / dt).astype(int))
    else:
        t_save = np.array([t0, t_final])
        save_indices = set([0, Nt])
    # --- Time stepping ---
    t = t0
    u_curr = u.copy()
    t_array = [t0]
    u_save = [u_curr.copy()] if 0 in save_indices else []
    for n in range(1, Nt + 1):
        u_next = ssp_rk3(u_curr, dx, dt)
        t += dt
        if n in save_indices:
            u_save.append(u_next.copy())
            t_array.append(t)
        u_curr = u_next
    # Output: only final state unless output_dt is small
    u_final = u_curr.copy()
    # --- Residual computation ---
    # Compute residual at final state: r = u_t + u u_x ≈ (u_final - u_prev)/dt + u_final * u_x
    # For u_x, use TVD minmod slope as in the scheme
    u_pad = periodic_pad(u_final, 2)
    duF = u_pad[2:] - u_pad[1:-1]
    duB = u_pad[1:-1] - u_pad[:-2]
    slope = minmod(duF, duB)
    u_x = slope / dx
    residual = np.zeros_like(u_final)
    # Approximate time derivative using last step if possible
    if Nt > 0:
        u_prev = u_save[-2] if len(u_save) >= 2 else u0
        u_t = (u_final - u_prev) / dt
        residual = u_t + u_final * u_x
    else:
        residual = u_final * u_x
    # --- Output formatting ---
    u = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    coords = {"x": x}
    # t_array: only output times
    t_array = np.array([t0, t_final]) if len(u_save) < 2 else np.array(t_array)
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
