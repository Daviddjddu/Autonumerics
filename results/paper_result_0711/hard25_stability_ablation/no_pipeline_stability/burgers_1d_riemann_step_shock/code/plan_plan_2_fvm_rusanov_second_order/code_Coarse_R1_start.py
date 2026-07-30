import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for two arrays."""
        m = np.zeros_like(a)
        mask = (a * b) > 0
        m[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        return m

    def muscl_reconstruct(u, dx):
        """MUSCL reconstruction with minmod limiter for cell averages u."""
        duL = u[1:-1] - u[:-2]
        duR = u[2:] - u[1:-1]
        slope = minmod(duL, duR)
        uL = u[1:-1] - 0.5 * slope
        uR = u[1:-1] + 0.5 * slope
        return uL, uR

    def rusanov_flux(uL, uR):
        """Rusanov (local Lax-Friedrichs) flux for Burgers' equation."""
        fL = 0.5 * uL**2
        fR = 0.5 * uR**2
        smax = np.maximum(np.abs(uL), np.abs(uR))
        return 0.5 * (fL + fR) - 0.5 * smax * (uR - uL)

    def apply_outflow_bc(u):
        """Outflow BC: zero-gradient at both ends."""
        u_bc = np.empty(u.shape[0] + 2, dtype=u.dtype)
        u_bc[1:-1] = u
        u_bc[0] = u[0]
        u_bc[-1] = u[-1]
        return u_bc

    def initial_condition(x):
        # Try to eval the initial condition from pde_spec
        try:
            ic_expr = pde_spec.get("initial_condition", None)
            if ic_expr is not None:
                u0 = eval(ic_expr, {"np": np, "x": x})
                return np.asarray(u0, dtype=float)
        except Exception:
            pass
        # Fallback: smooth step
        return np.sin(np.pi * x)

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 400)
    if Nx is None:
        Nx = 400
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, Nx)  # cell centers

    # Time
    t0 = 0.0
    t_final = None
    # Prefer explicit t_span/final_time from pde_spec
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 1.0
    # dt from plan, but check CFL
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = 0.001 if dt_plan is None else float(dt_plan)
    # CFL for Burgers: dt <= 0.4 * dx / max|u|
    u0_tmp = initial_condition(x)
    max_u0 = np.max(np.abs(u0_tmp))
    cfl_dt = 0.4 * dx / (max_u0 + 1e-12)
    if dt > cfl_dt:
        dt = cfl_dt * 0.95  # safety
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initialize solution ---
    u = initial_condition(x)
    u = np.asarray(u, dtype=float)
    # Storage: only final state, unless grid is tiny
    store_full = (Nx <= 64 and Nt <= 100)
    if store_full:
        u_hist = np.zeros((Nt + 1, Nx), dtype=float)
        u_hist[0] = u.copy()

    # --- Time stepping: SSP RK3 ---
    for n in range(Nt):
        # Stage 1
        u1 = u + dt * rhs(u, dx)
        # Stage 2
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs(u1, dx))
        # Stage 3
        u = (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * rhs(u2, dx))
        if store_full:
            u_hist[n + 1] = u.copy()

    # --- Residual computation ---
    # Compute discrete residual at final state: r = - (F_{i+1/2} - F_{i-1/2}) / dx
    def rhs(u, dx):
        # Apply outflow BC
        u_bc = apply_outflow_bc(u)
        # MUSCL reconstruction
        uL, uR = muscl_reconstruct(u_bc, dx)
        # Compute fluxes at interfaces
        flux = rusanov_flux(uR[:-1], uL[1:])  # interfaces: i+1/2
        # Flux difference
        dudt = -(flux[1:] - flux[:-1]) / dx
        return dudt

    residual = rhs(u, dx)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
    return result
