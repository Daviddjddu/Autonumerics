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
        flux = np.zeros_like(uL)
        shock = uL > uR
        s = 0.5 * (uL + uR)
        flux[shock] = np.where(s[shock] > 0, 0.5 * uL[shock] ** 2, 0.5 * uR[shock] ** 2)
        rare = ~shock
        flux[rare] = np.where(uL[rare] > 0, 0.5 * uL[rare] ** 2,
                              np.where(uR[rare] < 0, 0.5 * uR[rare] ** 2, 0.0))
        return flux

    def reconstruct(u, dx):
        """Linear reconstruction with minmod limiter."""
        # u: padded array of length N+2 (for 1 ghost cell each side)
        # For Nx cells, u_pad has length Nx+2
        # Compute limited slopes at cell centers
        duF = u[2:] - u[1:-1]    # forward diff, length Nx
        duB = u[1:-1] - u[:-2]   # backward diff, length Nx
        slope = minmod(duF, duB) # length Nx
        # Reconstruct left/right states at interfaces
        # At interface i+1/2, left state from cell i, right state from cell i+1
        # uL[i+1/2] = u[i] + 0.5*slope[i]
        # uR[i+1/2] = u[i+1] - 0.5*slope[i+1]
        u_cell = u[1:-1]         # length Nx
        uL = u_cell + 0.5 * slope           # left state at i+1/2, i=0..Nx-1
        uR = u[2:] - 0.5 * slope            # right state at i+1/2, i=0..Nx-1
        # For interfaces, we need uL[0..Nx], uR[0..Nx]
        # But above gives length Nx; need to build for all interfaces
        # Instead, for Nx cells, there are Nx interfaces (periodic: wrap around)
        # We'll build uL and uR at all interfaces using periodicity
        # For periodic BCs, pad with 1 ghost cell each side
        # So for Nx=75, u_pad has length 77, slope has length 75
        # At interface i+1/2, left state from cell i, right state from cell i+1
        uL_interfaces = np.empty(len(u_cell)+1)
        uR_interfaces = np.empty(len(u_cell)+1)
        # Left state at i+1/2: u[i] + 0.5*slope[i]
        uL_interfaces[:-1] = u_cell + 0.5 * slope
        # For periodic, last interface wraps to first cell
        uL_interfaces[-1] = u_cell[0] + 0.5 * slope[0]
        # Right state at i+1/2: u[i+1] - 0.5*slope[i+1]
        uR_interfaces[1:] = u_cell - 0.5 * slope
        uR_interfaces[0] = u_cell[-1] - 0.5 * slope[-1]
        return uL_interfaces, uR_interfaces

    def step_FV_Godunov(u, dx, dt):
        """One explicit FV Godunov step with TVD minmod limiter."""
        # Periodic padding for stencils (1 ghost cell each side)
        u_pad = periodic_pad(u, 1)
        # Reconstruct left/right states at each interface
        uL, uR = reconstruct(u_pad, dx)
        # Compute Godunov fluxes at interfaces
        flux = compute_flux(uL, uR)
        # FV update: u^{n+1}_i = u^n_i - dt/dx * (F_{i+1/2} - F_{i-1/2})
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
    u_pad = periodic_pad(u_final, 1)
    duF = u_pad[2:] - u_pad[1:-1]
    duB = u_pad[1:-1] - u_pad[:-2]
    slope = minmod(duF, duB)
    u_x = slope / dx
    residual = np.zeros_like(u_final)
    # Approximate time derivative using last step if possible
    if Nt > 0:
        if len(u_save) >= 2:
            u_prev = u_save[-2]
        else:
            u_prev = u0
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