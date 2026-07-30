import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod slope limiter."""
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    def flux(S, M):
        """Fractional flow function f(S) = S^2 / (S^2 + M*(1-S)^2)"""
        S = np.clip(S, 0.0, 1.0)
        denom = S**2 + M * (1 - S)**2
        # Avoid division by zero
        denom = np.where(denom < 1e-14, 1e-14, denom)
        return S**2 / denom

    def flux_prime(S, M):
        """df/dS for maximum speed (for CFL)"""
        S = np.clip(S, 0.0, 1.0)
        num = 2*S*(S**2 + M*(1-S)**2) - S**2*(2*S - 2*M*(1-S))
        denom = (S**2 + M*(1-S)**2)**2
        denom = np.where(denom < 1e-14, 1e-14, denom)
        return num / denom

    def apply_bc(S):
        # Dirichlet at x=0: S[0] = 1
        S[0] = 1.0
        # Outflow at x=1: zero-gradient (copy from previous cell)
        S[-1] = S[-2]
        return S

    def muscl_reconstruct(S, M):
        """MUSCL reconstruction with minmod limiter for cell interface values."""
        # S: (Nx,)
        # Compute limited slopes
        dS_left = S[1:-1] - S[:-2]
        dS_right = S[2:] - S[1:-1]
        slope = minmod(dS_left, dS_right)
        # Left and right states at i+1/2 interfaces
        S_L = S[1:-1] + 0.5 * slope
        S_R = S[2:] - 0.5 * minmod(S[2:] - S[1:-1], S[1:-1] - S[:-2])
        return S_L, S_R

    def compute_rhs(S, dx, M):
        """Compute RHS: -d/dx f(S) using MUSCL and Godunov flux."""
        Nx = S.shape[0]
        # Extend S for ghost cells (for BCs)
        S_ext = np.empty(Nx + 2)
        S_ext[1:-1] = S
        # Apply BCs to ghost cells
        # Left ghost: Dirichlet S=1
        S_ext[0] = 1.0
        # Right ghost: outflow (copy last real cell)
        S_ext[-1] = S_ext[-2]
        # MUSCL reconstruction at interfaces
        S_L, S_R = muscl_reconstruct(S_ext, M)  # S_L, S_R: (Nx,)
        # Compute numerical flux at interfaces i+1/2 (Nx+1 interfaces)
        # For Godunov flux, upwind for scalar conservation law
        # At each interface, use left and right reconstructed states
        # Compute fluxes at interfaces
        fluxes = np.zeros(Nx + 1)
        for i in range(Nx + 1):
            SL = S_L[i-1] if i > 0 else 1.0  # left state at interface
            SR = S_R[i] if i < Nx else S_ext[-1]  # right state at interface
            # Compute local speeds
            fL = flux(SL, M)
            fR = flux(SR, M)
            sL = flux_prime(SL, M)
            sR = flux_prime(SR, M)
            smax = max(sL, sR, 0.0)
            smin = min(sL, sR, 0.0)
            # Local Lax-Friedrichs/Rusanov flux (robust fallback for sharp fronts)
            alpha = max(abs(sL), abs(sR))
            fluxes[i] = 0.5 * (fL + fR) - 0.5 * alpha * (SR - SL)
        # Compute RHS: - (F_{i+1/2} - F_{i-1/2}) / dx
        rhs = -(fluxes[1:] - fluxes[:-1]) / dx
        return rhs

    def compute_residual(S, dx, M):
        """Discrete residual at final state."""
        rhs = compute_rhs(S, dx, M)
        return rhs

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 300)
    if Nx is None:
        Nx = 300
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    if t_final != t1:
        t1 = t_final
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Parameters
    M = pde_spec.get("parameters", {}).get("M", 0.5)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "0")
    try:
        S0 = eval(ic_expr, {"np": np, "x": x, "M": M})
        S0 = np.asarray(S0, dtype=float)
        if S0.shape != (Nx,):
            S0 = np.full((Nx,), float(S0))
    except Exception:
        S0 = np.zeros(Nx, dtype=float)
    # Apply initial BCs
    S0[0] = 1.0
    S0[-1] = S0[-2]
    # Time step
    # Compute max wave speed for CFL
    max_speed = np.max(np.abs(flux_prime(np.array([0.0, 1.0]), M)))
    if max_speed < 1e-8:
        max_speed = 1.0
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.9)
    dt_cfl = cfl * dx / max_speed
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    # Ensure final time is reached exactly
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt
    # Output times
    if output_dt is not None:
        t_save = np.arange(t0, t1 + 1e-12, output_dt)
        if t_save[-1] < t1 - 1e-10:
            t_save = np.append(t_save, t1)
    else:
        t_save = np.array([t1])
    # --- Time stepping ---
    S = S0.copy()
    t = t0
    t_array = [t0]
    S_save = []
    save_steps = set()
    for tsave in t_save:
        step = int(round((tsave - t0) / dt))
        save_steps.add(step)
    # Only store full time history if grid and Nt are tiny
    store_full = (Nx <= 32 and Nt <= 100)
    if store_full:
        S_save.append(S.copy())
    # Main time loop
    for n in range(1, Nt + 1):
        # Strong stability preserving RK3 (Shu-Osher)
        S1 = S + dt * compute_rhs(S, dx, M)
        S1 = apply_bc(S1)
        S2 = 0.75 * S + 0.25 * (S1 + dt * compute_rhs(S1, dx, M))
        S2 = apply_bc(S2)
        S_new = (1.0/3.0) * S + (2.0/3.0) * (S2 + dt * compute_rhs(S2, dx, M))
        S_new = apply_bc(S_new)
        S = S_new
        t = t0 + n * dt
        if n in save_steps:
            S_save.append(S.copy())
            t_array.append(t)
    # Output
    if len(S_save) == 0:
        u = S.copy()
        t_array = np.array([t])
    elif len(S_save) == 1:
        u = S_save[-1]
        t_array = np.array([t_array[-1]])
    else:
        u = S_save[-1]
        t_array = np.array(t_array)
    # Residual at final state
    residual = compute_residual(u, dx, M)
    # Output dict
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
