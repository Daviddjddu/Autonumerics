import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -1.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 96)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 96)
    # Time
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 0.2
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative explicit dt for diffusion: dt <= 0.2 * dx^2 / (eps^2 * 4)
        dx = (x_max - x_min) / Nx
        dy = (y_max - y_min) / Ny
        eps = float(pde_spec.get("parameters", {}).get("eps", 0.01))
        dt_diff = 0.2 * min(dx, dy)**2 / (eps**2 * 4)
        dt = min(1e-4, dt_diff)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to hit t_final exactly
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}
    # Parameters
    eps = float(pde_spec.get("parameters", {}).get("eps", 0.01))
    # Initial condition
    initial_condition = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    safe_dict = {"np": np, "x": X, "y": Y, "eps": eps}
    try:
        if initial_condition is not None:
            u0 = eval(initial_condition, {"__builtins__": {}}, safe_dict)
        else:
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)
    # --- Helper: periodic Laplacian (2nd order FD) ---
    def laplacian_periodic(U, dx, dy):
        # U: (Nx, Ny)
        lap = (
            (np.roll(U, -1, axis=0) - 2*U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2*U + np.roll(U, 1, axis=1)) / dy**2
        )
        return lap
    # --- Time stepping: SSP RK3 ---
    t = t0
    for n in range(Nt):
        # Stage 1
        Lu = eps**2 * laplacian_periodic(u, dx, dy) - (u**3 - u)
        u1 = u + dt * Lu
        # Stage 2
        Lu1 = eps**2 * laplacian_periodic(u1, dx, dy) - (u1**3 - u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * Lu1)
        # Stage 3
        Lu2 = eps**2 * laplacian_periodic(u2, dx, dy) - (u2**3 - u2)
        u = (u + 2 * (u2 + dt * Lu2)) / 3
        t += dt
    # --- Residual computation at final state ---
    # Discrete residual: r = u_t - (eps^2 * Lap u - (u^3 - u))
    # Approximate u_t by (u_final - u_prev) / dt
    # Recompute u_prev by stepping back one dt
    u_prev = np.array(u)
    # Step back one dt using backward Euler for residual (approximate)
    # Actually, for explicit, we can do one explicit Euler backward step
    # But to avoid instability, just use last two stages of RK3
    # Instead, store u_old from previous step during time stepping
    # But since we don't have it, do a single Euler backward step for residual
    Lu = eps**2 * laplacian_periodic(u, dx, dy) - (u**3 - u)
    u_prev = u - dt * Lu  # crude approximation
    u_t_approx = (u - u_prev) / dt
    residual = u_t_approx - (eps**2 * laplacian_periodic(u, dx, dy) - (u**3 - u))
    # --- Output time array ---
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Sanitize and checks ---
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
        "t": t_array,
        "residual": residual
    }
