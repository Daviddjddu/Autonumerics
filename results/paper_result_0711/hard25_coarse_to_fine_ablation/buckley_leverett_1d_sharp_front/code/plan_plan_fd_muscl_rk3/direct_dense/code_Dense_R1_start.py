import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod slope limiter."""
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    def fractional_flow(S, M):
        """Buckley-Leverett fractional flow function."""
        S = np.clip(S, 0.0, 1.0)
        denom = S**2 + M * (1 - S)**2
        # Avoid division by zero
        denom = np.where(denom < 1e-12, 1e-12, denom)
        return S**2 / denom

    def df_dS(S, M):
        """Derivative of fractional flow with respect to S."""
        S = np.clip(S, 0.0, 1.0)
        num = 2*S*(S**2 + M*(1-S)**2) - S**2*(2*S - 2*M*(1-S))
        denom = (S**2 + M*(1-S)**2)**2
        denom = np.where(denom < 1e-12, 1e-12, denom)
        return num / denom

    def muscl_reconstruct(u, dx, M):
        """MUSCL reconstruction with minmod limiter for Buckley-Leverett flux."""
        # Compute slopes
        duL = u[1:-1] - u[:-2]
        duR = u[2:] - u[1:-1]
        slope = minmod(duL, duR)
        # Left and right states at each interface
        uL = u[1:-1] + 0.5 * slope
        uR = u[2:] - 0.5 * minmod(u[2:] - u[1:-1], u[1:-1] - u[:-2])
        return uL, uR

    def compute_flux(u, M):
        """Compute numerical flux at cell interfaces using MUSCL and Godunov upwinding."""
        # Extend u for boundary conditions (ghost cells)
        u_ext = np.zeros(len(u) + 2)
        # Left BC: Dirichlet S=1 at x=0
        u_ext[0] = 1.0
        u_ext[1:-1] = u
        # Right BC: outflow (zero-gradient)
        u_ext[-1] = u_ext[-2]
        # MUSCL reconstruction at interfaces
        uL, uR = muscl_reconstruct(u_ext, dx, M)
        # Compute fluxes at interfaces
        flux = np.zeros(len(u) + 1)
        for i in range(len(flux)):
            # For interface i, left state is uR[i-1], right state is uL[i] (except at boundaries)
            if i == 0:
                # Left boundary: inflow, Dirichlet S=1
                SL = 1.0
                SR = uL[0]
            elif i == len(flux) - 1:
                # Right boundary: outflow, use last cell value
                SL = uR[-1]
                SR = uR[-1]
            else:
                SL = uR[i-1]
                SR = uL[i]
            # Compute local speeds
            fL = fractional_flow(SL, M)
            fR = fractional_flow(SR, M)
            aL = df_dS(SL, M)
            aR = df_dS(SR, M)
            smax = max(abs(aL), abs(aR))
            # Rusanov (local Lax-Friedrichs) flux for robustness
            flux[i] = 0.5 * (fL + fR) - 0.5 * smax * (SR - SL)
        return flux

    def rhs(u, dx, M):
        """Compute spatial derivative (finite volume update) for Buckley-Leverett."""
        flux = compute_flux(u, M)
        dudt = -(flux[1:] - flux[:-1]) / dx
        return dudt

    def apply_boundary(u):
        """Apply boundary conditions: Dirichlet at left, outflow at right."""
        u[0] = 1.0
        # Outflow at right: do nothing (already handled in flux)
        return u

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)
    # Parameters
    M = pde_spec.get("parameters", {}).get("M", 0.5)
    # Time
    t0 = 0.0
    t_final = 0.5
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"][0], pde_spec["t_span"][1]
    elif "final_time" in pde_spec:
        t_final = pde_spec["final_time"]
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = plan["time_stepping"]["t_final"]
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Compute max wave speed for CFL
    max_speed = 1.0  # Conservative upper bound for Buckley-Leverett
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.9)
    dt_cfl = cfl * dx / max_speed
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        t_save = np.arange(t0, t_final + 1e-10, output_dt)
        if t_save[-1] < t_final - 1e-8:
            t_save = np.append(t_save, t_final)
    else:
        t_save = np.array([t0, t_final])
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "0")
    try:
        S0 = eval(ic_expr, {"np": np, "x": x, "M": M})
        S0 = np.asarray(S0, dtype=float)
        if S0.shape != (Nx,):
            S0 = np.full((Nx,), float(S0))
    except Exception:
        S0 = np.zeros(Nx)
    # --- Time stepping ---
    u = S0.copy()
    t = t0
    t_array = [t0]
    u_save = []
    save_indices = set()
    for idx, tsave in enumerate(t_save):
        n = int(round((tsave - t0) / dt))
        save_indices.add(n)
    # Save initial state if requested
    if 0 in save_indices:
        u_save.append(u.copy())
        t_array.append(t0)
    # Main RK3 loop
    for n in range(1, Nt + 1):
        # TVD RK3
        u0 = u.copy()
        # Stage 1
        k1 = rhs(u0, dx, M)
        u1 = u0 + dt * k1
        u1 = apply_boundary(u1)
        # Stage 2
        k2 = rhs(u1, dx, M)
        u2 = 0.75 * u0 + 0.25 * (u1 + dt * k2)
        u2 = apply_boundary(u2)
        # Stage 3
        k3 = rhs(u2, dx, M)
        u = (1.0 / 3.0) * u0 + (2.0 / 3.0) * (u2 + dt * k3)
        u = apply_boundary(u)
        t = t0 + n * dt
        # Save if at output time
        if n in save_indices:
            u_save.append(u.copy())
            t_array.append(t)
    # Output
    if len(u_save) == 0:
        u_save = [u.copy()]
        t_array = [t]
    # Only return final state unless output_dt is very small
    u_out = u_save[-1]
    t_out = np.array([t_array[-1]])
    # --- Residual computation ---
    # Use discrete residual: r = u_t + (f(u))_x
    # Approximate u_t by last time step
    if len(u_save) >= 2:
        u_prev = u_save[-2]
        dt_res = t_array[-1] - t_array[-2]
        ut = (u_out - u_prev) / dt_res
    else:
        ut = np.zeros_like(u_out)
    # Compute spatial flux divergence at final state
    flux = compute_flux(u_out, M)
    fx = (flux[1:] - flux[:-1]) / dx
    residual = ut + fx
    # --- Output formatting ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape
    result = {
        "u": u_out,
        "coords": {"x": x},
        "t": t_out,
        "residual": residual
    }
    return result
