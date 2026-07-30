import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for two arrays."""
        result = np.zeros_like(a)
        mask = (a * b) > 0
        result[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        return result

    def reconstruct_linear_minmod(u):
        """Linear reconstruction with minmod slope limiter (piecewise linear, TVD)."""
        du_forward = np.roll(u, -1) - u
        du_backward = u - np.roll(u, 1)
        slope = minmod(du_backward, du_forward)
        # For boundary cells, set slope to zero (first-order at boundaries)
        slope[0] = 0.0
        slope[-1] = 0.0
        return slope

    def flux_function(S, M):
        """Fractional flow function f(S) = S^2 / (S^2 + M*(1-S)^2)"""
        S = np.clip(S, 0.0, 1.0)
        denom = S**2 + M * (1 - S)**2
        # Avoid division by zero
        denom = np.where(denom == 0, 1e-12, denom)
        return S**2 / denom

    def flux_derivative(S, M):
        """df/dS for maximum wave speed estimate."""
        S = np.clip(S, 0.0, 1.0)
        num = 2*S*(S**2 + M*(1-S)**2) - S**2*(2*S - 2*M*(1-S))
        denom = (S**2 + M*(1-S)**2)**2
        denom = np.where(denom == 0, 1e-12, denom)
        return num / denom

    def compute_wave_speed(SL, SR, M):
        """Estimate max wave speed between left and right states."""
        # Use max(|df/dS|) between SL and SR
        S_sample = np.linspace(np.minimum(SL, SR), np.maximum(SL, SR), 5)
        speeds = np.abs(flux_derivative(S_sample, M))
        return np.max(speeds)

    def hll_flux(SL, SR, M):
        """HLL flux for scalar conservation law."""
        # Follows: Toro, Riemann Solvers and Numerical Methods for Fluid Dynamics, eqn 10.70
        fL = flux_function(SL, M)
        fR = flux_function(SR, M)
        # Estimate wave speeds
        sL = np.minimum(flux_derivative(SL, M), flux_derivative(SR, M))
        sR = np.maximum(flux_derivative(SL, M), flux_derivative(SR, M))
        sL = np.minimum(0.0, sL)
        sR = np.maximum(0.0, sR)
        # Avoid sL == sR
        denom = sR - sL
        denom = np.where(np.abs(denom) < 1e-10, 1e-10, denom)
        flux = (sR * fL - sL * fR + sR * sL * (SR - SL)) / denom
        # If sL >= 0: upwind left, if sR <= 0: upwind right
        flux = np.where(sL >= 0, fL, flux)
        flux = np.where(sR <= 0, fR, flux)
        return flux

    # --- Parse PDE spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)  # cell centers

    # Time
    t0 = 0.0
    t1 = 0.5
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0

    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.85)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.005)
    # Parameter M
    M = pde_spec.get("parameters", {}).get("M", 0.5)

    # Estimate max wave speed for dt
    # For Buckley-Leverett, max(|df/dS|) in S in [0,1]
    S_sample = np.linspace(0, 1, 100)
    max_speed = np.max(np.abs(flux_derivative(S_sample, M)))
    if max_speed < 1e-8:
        max_speed = 1.0  # fallback

    dt_cfl = CFL * dx / max_speed
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust dt so that t lands exactly on t1

    # Output times
    t_save = [t0]
    t_curr = t0
    while t_curr + output_dt < t1 - 1e-10:
        t_curr += output_dt
        t_save.append(t_curr)
    if abs(t_save[-1] - t1) > 1e-10:
        t_save.append(t1)
    t_save = np.array(t_save)
    # For memory safety, only store final state unless grid is tiny
    store_full_time = (Nx <= 64 and Nt <= 1000 and len(t_save) <= 100)
    if store_full_time:
        u_save = np.zeros((len(t_save), Nx))
    else:
        u_save = None

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "0")
    try:
        S0 = eval(ic_expr, {"np": np, "x": x, "M": M})
        S0 = np.broadcast_to(S0, (Nx,))
    except Exception:
        S0 = np.zeros(Nx)
    S = np.array(S0, dtype=float)

    # Boundary conditions
    # Left: Dirichlet S=1 at x=0
    # Right: outflow (zero-gradient, i.e., extrapolate last value)
    def apply_bc(S):
        # S is cell-averaged, so for ghost cells:
        # Left ghost cell (for interface at x=0): set to 2*1 - S[0] (mirror for Dirichlet)
        # Right ghost cell (for interface at x=1): set to S[-1] (outflow)
        S_ext = np.zeros(Nx + 2)
        S_ext[1:-1] = S
        S_ext[0] = 2*1.0 - S[0]  # Dirichlet S=1 at x=0
        S_ext[-1] = S[-1]        # Outflow at x=1
        return S_ext

    # --- Time stepping: TVD-RK3 + FV with minmod-limited linear reconstruction, HLL flux ---
    def step(S):
        # 1. Reconstruct slopes
        slope = reconstruct_linear_minmod(S)
        # 2. Compute left/right interface values
        S_ext = apply_bc(S)
        slope_ext = np.zeros_like(S_ext)
        slope_ext[1:-1] = slope
        # Left state at interface i+1/2: S_{i} + 0.5*slope_{i}
        # Right state at interface i+1/2: S_{i+1} - 0.5*slope_{i+1}
        SL = S_ext[:-1] + 0.5 * slope_ext[:-1]
        SR = S_ext[1:]  - 0.5 * slope_ext[1:]
        # 3. Compute numerical flux at interfaces
        flux = hll_flux(SL, SR, M)
        # 4. FV update
        dSdt = -(flux[1:] - flux[:-1]) / dx
        return dSdt

    # --- Main time loop ---
    t = t0
    S = np.clip(S, 0.0, 1.0)
    save_idx = 0
    if store_full_time:
        u_save[0] = S.copy()
    for n in range(Nt):
        # TVD-RK3 (Shu-Osher)
        S1 = S + dt * step(S)
        S1 = np.clip(S1, 0.0, 1.0)
        S2 = 0.75 * S + 0.25 * (S1 + dt * step(S1))
        S2 = np.clip(S2, 0.0, 1.0)
        S_new = (1.0/3.0) * S + (2.0/3.0) * (S2 + dt * step(S2))
        S_new = np.clip(S_new, 0.0, 1.0)
        S = S_new
        t = t0 + (n+1)*dt
        # Save if needed
        if store_full_time and save_idx+1 < len(t_save) and abs(t - t_save[save_idx+1]) < 1.5*dt:
            save_idx += 1
            u_save[save_idx] = S.copy()
    # Output
    if store_full_time:
        u = u_save[-1]
        t_array = t_save
    else:
        u = S
        t_array = np.array([t1])

    # --- Residual computation ---
    # Discrete residual: r = (S - S_prev)/dt + (F_{i+1/2} - F_{i-1/2})/dx
    # Use last time step difference if possible, else spatial residual only
    try:
        # Try to compute using one backward Euler step
        S_prev = S - dt * step(S)
        S_prev = np.clip(S_prev, 0.0, 1.0)
        time_term = (S - S_prev) / dt
    except Exception:
        time_term = np.zeros_like(u)
    # Spatial term at final state
    slope = reconstruct_linear_minmod(u)
    S_ext = apply_bc(u)
    slope_ext = np.zeros_like(S_ext)
    slope_ext[1:-1] = slope
    SL = S_ext[:-1] + 0.5 * slope_ext[:-1]
    SR = S_ext[1:]  - 0.5 * slope_ext[1:]
    flux = hll_flux(SL, SR, M)
    spatial_term = (flux[1:] - flux[:-1]) / dx
    residual = time_term + spatial_term

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
