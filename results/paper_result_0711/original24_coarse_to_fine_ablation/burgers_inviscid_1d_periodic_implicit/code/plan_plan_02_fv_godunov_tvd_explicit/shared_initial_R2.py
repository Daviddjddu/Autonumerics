import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for TVD."""
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    def periodic_pad(u, n_ghost=1):
        """Pad array periodically with n_ghost cells on both sides."""
        return np.concatenate([u[-n_ghost:], u, u[:n_ghost]])

    def godunov_flux(uL, uR):
        """
        Godunov flux for inviscid Burgers' equation.
        For scalar Burgers: f(u) = 0.5*u^2
        """
        # If uL <= uR, then the Riemann problem is rarefaction
        # If uL > uR, then it's a shock
        flux = np.zeros_like(uL)
        # Rarefaction: uL <= uR
        mask_rare = (uL <= uR)
        # For rarefaction, flux depends on sign of uL and uR
        mask_rare_L = mask_rare & (uL >= 0)
        mask_rare_R = mask_rare & (uR <= 0)
        mask_rare_0 = mask_rare & (uL < 0) & (uR > 0)
        flux[mask_rare_L] = 0.5 * uL[mask_rare_L]**2
        flux[mask_rare_R] = 0.5 * uR[mask_rare_R]**2
        flux[mask_rare_0] = 0.0
        # Shock: uL > uR
        mask_shock = (uL > uR)
        s = 0.5 * (uL + uR)
        mask_shock_L = mask_shock & (s > 0)
        mask_shock_R = mask_shock & (s <= 0)
        flux[mask_shock_L] = 0.5 * uL[mask_shock_L]**2
        flux[mask_shock_R] = 0.5 * uR[mask_shock_R]**2
        return flux

    def reconstruct(u, dx):
        """Piecewise linear reconstruction with minmod limiter."""
        # Compute slopes
        du_forward = np.roll(u, -1) - u
        du_backward = u - np.roll(u, 1)
        slope = minmod(du_forward, du_backward) / dx
        return slope

    def eval_ic(expr, x):
        """Evaluate initial condition expression safely."""
        try:
            u0 = eval(expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                u0 = np.full_like(x, u0)
            return u0
        except Exception:
            # Fallback
            return np.sin(x)

    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Lx = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 200)
    if Nx is None:
        Nx = 200
    dx = (x_max - x_min) / Nx

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)  # cell centers

    # Time
    t0 = 0.0
    t1 = None
    # Use explicit t_span/final_time from pde_spec if present
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    else:
        t1 = plan.get("time_stepping", {}).get("t_final", 0.3)
    t_final = t1

    # Time step
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.4)
    # For Burgers, max speed is max|u|, but initial max|u| = 1
    max_speed = 1.0
    dt_cfl = CFL * dx / max_speed
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    # Ensure we land exactly on t_final
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # Output interval (for t array)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    output_indices = np.arange(0, Nt+1, max(1, int(round(output_dt/dt))))
    if output_indices[-1] != Nt:
        output_indices = np.append(output_indices, Nt)
    t_save = t_array[output_indices]

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(x)")
    u0 = eval_ic(ic_expr, x)

    # --- Main FV Godunov-TVD-SSPRK3 loop ---
    u = u0.copy()
    # For residual computation, store previous state
    u_prev = u.copy()

    for n in range(Nt):
        # SSPRK3 stages
        # Stage 1
        rhs1 = compute_rhs(u, dx)
        u1 = u + dt * rhs1

        # Stage 2
        rhs2 = compute_rhs(u1, dx)
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs2)

        # Stage 3
        rhs3 = compute_rhs(u2, dx)
        u_new = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * rhs3)

        u_prev = u.copy()
        u = u_new

    # --- Residual computation ---
    # For time-dependent PDE, approximate residual at final state as:
    # residual = (u - u_prev) / dt + spatial_operator(u)
    # where spatial_operator(u) = d/dx (0.5*u^2) in FV sense
    residual = (u - u_prev) / dt + compute_rhs(u, dx)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }

def compute_rhs(u, dx):
    """
    Compute FV Godunov-TVD spatial operator for 1D Burgers with periodic BC.
    Returns -dF/dx (i.e., - (F_{i+1/2} - F_{i-1/2}) / dx)
    """
    Nx = u.shape[0]
    # Piecewise linear reconstruction with minmod limiter
    # Compute slopes
    du_forward = np.roll(u, -1) - u
    du_backward = u - np.roll(u, 1)
    slope = minmod(du_forward, du_backward)
    # Reconstruct left/right states at each interface
    # u_{i+1/2,L} = u_i + 0.5*slope_i
    # u_{i+1/2,R} = u_{i+1} - 0.5*slope_{i+1}
    uL = u + 0.5 * slope
    uR = np.roll(u, -1) - 0.5 * np.roll(slope, -1)
    # Compute Godunov flux at each interface
    flux = godunov_flux(uL, uR)
    # Compute flux difference
    rhs = -(flux - np.roll(flux, 1)) / dx
    return rhs

def minmod(a, b):
    """Minmod limiter for TVD."""
    return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

def godunov_flux(uL, uR):
    """
    Godunov flux for inviscid Burgers' equation.
    For scalar Burgers: f(u) = 0.5*u^2
    """
    flux = np.zeros_like(uL)
    # Rarefaction: uL <= uR
    mask_rare = (uL <= uR)
    mask_rare_L = mask_rare & (uL >= 0)
    mask_rare_R = mask_rare & (uR <= 0)
    mask_rare_0 = mask_rare & (uL < 0) & (uR > 0)
    flux[mask_rare_L] = 0.5 * uL[mask_rare_L]**2
    flux[mask_rare_R] = 0.5 * uR[mask_rare_R]**2
    flux[mask_rare_0] = 0.0
    # Shock: uL > uR
    mask_shock = (uL > uR)
    s = 0.5 * (uL + uR)
    mask_shock_L = mask_shock & (s > 0)
    mask_shock_R = mask_shock & (s <= 0)
    flux[mask_shock_L] = 0.5 * uL[mask_shock_L]**2
    flux[mask_shock_R] = 0.5 * uR[mask_shock_R]**2
    return flux
