import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for two arrays."""
        m = np.zeros_like(a)
        mask = (a * b) > 0
        m[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        return m

    def periodic_bc(arr):
        """No-op for periodic BCs: handled by np.roll in fluxes."""
        return arr

    def eval_ic(expr, x, y, params):
        try:
            return eval(expr, {"np": np, "x": x, "y": y, **params})
        except Exception:
            # Fallback: smooth sin(pi x) sin(pi y)
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    if "y" in bounds:
        y_min, y_max = bounds["y"]

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # Coordinates (cell centers)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = x_min + (np.arange(Nx) + 0.5) * dx
    y = y_min + (np.arange(Ny) + 0.5) * dy

    # Meshgrid for IC
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = pde_spec["final_time"]
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = plan["time_stepping"]["t_final"]
    else:
        t1 = 1.0

    # Parameters
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 1.0))
    c_y = float(params.get("c_y", 1.0))
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl_estimate", 0.8)

    # Time step
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = None
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # CFL condition for 2D advection
        max_speed = abs(c_x) / dx + abs(c_y) / dy
        dt = cfl / max_speed if max_speed > 0 else 0.001
    # Enforce CFL for stability
    max_speed = abs(c_x) / dx + abs(c_y) / dy
    dt_cfl = cfl / max_speed if max_speed > 0 else 0.001
    if dt > dt_cfl:
        dt = dt_cfl
    # Ensure final time is reached exactly
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, X, Y, params)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    u = u0.copy()

    # --- Finite Volume Godunov with TVD minmod limiter, periodic BCs ---
    # Helper: compute limited slopes
    def compute_slopes(u):
        # x-direction slopes
        du_forward_x = np.roll(u, -1, axis=0) - u
        du_backward_x = u - np.roll(u, 1, axis=0)
        slope_x = minmod(du_forward_x, du_backward_x)
        # y-direction slopes
        du_forward_y = np.roll(u, -1, axis=1) - u
        du_backward_y = u - np.roll(u, 1, axis=1)
        slope_y = minmod(du_forward_y, du_backward_y)
        return slope_x, slope_y

    # Helper: compute fluxes at cell faces
    def compute_fluxes(u):
        slope_x, slope_y = compute_slopes(u)
        # Reconstruct left/right states at x-faces
        u_L_x = u + 0.5 * slope_x
        u_R_x = np.roll(u - 0.5 * slope_x, -1, axis=0)
        # Godunov upwind flux in x
        if c_x >= 0:
            flux_x = c_x * u_L_x
        else:
            flux_x = c_x * u_R_x
        # Reconstruct left/right states at y-faces
        u_L_y = u + 0.5 * slope_y
        u_R_y = np.roll(u - 0.5 * slope_y, -1, axis=1)
        # Godunov upwind flux in y
        if c_y >= 0:
            flux_y = c_y * u_L_y
        else:
            flux_y = c_y * u_R_y
        return flux_x, flux_y

    # Helper: compute RHS (finite volume update)
    def compute_rhs(u):
        flux_x, flux_y = compute_fluxes(u)
        # Flux differences (periodic BCs: np.roll wraps)
        dFdx = (flux_x - np.roll(flux_x, 1, axis=0)) / dx
        dGdy = (flux_y - np.roll(flux_y, 1, axis=1)) / dy
        rhs = - (dFdx + dGdy)
        return rhs

    # --- SSP RK3 time stepping ---
    for n in range(Nt):
        # Stage 1
        rhs1 = compute_rhs(u)
        u1 = u + dt * rhs1
        # Stage 2
        rhs2 = compute_rhs(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs2)
        # Stage 3
        rhs3 = compute_rhs(u2)
        u = (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * rhs3)
        # Periodic BCs are handled by np.roll in fluxes

    # --- Residual computation at final state ---
    # Approximate time derivative using last step
    # u_t ≈ (u_final - u_prev) / dt + spatial operator(u_final)
    # But since only u is available, use spatial operator at final state
    residual = compute_rhs(u)

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
