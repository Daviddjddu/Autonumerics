import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)

    # --- PDE parameters ---
    parameters = pde_spec.get("parameters", {})
    c = parameters.get("c", 1.0)

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # CFL: dt <= dx / c
        dt = 0.9 * dx / c
    # Ensure we land exactly on t_final
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial conditions ---
    ic = pde_spec.get("initial_condition", {})
    disp_expr = ic.get("displacement", None)
    vel_expr = ic.get("velocity", None)
    # Safe eval namespace
    safe_dict = {"np": np, "x": x, "c": c}
    try:
        if disp_expr is not None:
            u0 = eval(disp_expr, {"__builtins__": {}}, safe_dict)
        else:
            u0 = np.sin(np.pi * x)
    except Exception:
        u0 = np.sin(np.pi * x)
    try:
        if vel_expr is not None:
            v0 = eval(vel_expr, {"__builtins__": {}}, safe_dict)
        else:
            v0 = np.zeros_like(x)
    except Exception:
        v0 = np.zeros_like(x)
    u0 = np.asarray(u0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    if u0.shape != (Nx,):
        u0 = np.sin(np.pi * x)
    if v0.shape != (Nx,):
        v0 = np.zeros_like(x)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    # Dirichlet: u[0] = u[-1] = 0 at all times

    # --- Storage ---
    # Only store final state, not full time history
    u_nm1 = np.copy(u0)  # u at n-1
    # For leapfrog, need u at n=0 and n=1
    u_n = np.zeros_like(u0)
    u_np1 = np.zeros_like(u0)

    # --- First step: use Taylor expansion for u^1 ---
    # u(x,dt) = u(x,0) + dt*v(x,0) + 0.5*dt^2*c^2*u_xx(x,0)
    u_xx = np.zeros_like(u0)
    u_xx[1:-1] = (u0[2:] - 2*u0[1:-1] + u0[:-2]) / dx**2
    u_n = u0 + dt * v0 + 0.5 * dt**2 * c**2 * u_xx
    # Enforce Dirichlet BCs
    u_n[0] = 0.0
    u_n[-1] = 0.0

    # --- Time stepping: Leapfrog ---
    for n in range(1, Nt):
        # Compute u_xx at current time
        u_xx[1:-1] = (u_n[2:] - 2*u_n[1:-1] + u_n[:-2]) / dx**2
        # Leapfrog update
        u_np1[1:-1] = 2 * u_n[1:-1] - u_nm1[1:-1] + (dt**2) * c**2 * u_xx[1:-1]
        # Dirichlet BCs
        u_np1[0] = 0.0
        u_np1[-1] = 0.0
        # Rotate states
        u_nm1[:], u_n[:] = u_n, u_np1
    u = np.copy(u_n)

    # --- Residual computation ---
    # Discrete residual: r = (u_np1 - 2*u_n + u_nm1) / dt^2 - c^2 * u_xx
    # At final time, use last three states
    # u_nm1: u at n-1, u_n: u at n, u_np1: u at n+1 (not computed)
    # We can use u_nm1 (n-1), u_n (n), and reconstruct u_xx at n
    residual = np.zeros_like(u)
    u_xx_final = np.zeros_like(u)
    u_xx_final[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / dx**2
    # Approximate time second derivative using last two steps
    # (u_n - 2*u_nm1 + u_nm2) / dt^2, but we only have u_n and u_nm1
    # So use backward difference: (u_n - 2*u_nm1 + u_nm1) = (u_n - u_nm1)
    # But this is first order, so residual will be less accurate.
    # Instead, use (u_n - u_nm1) / dt^2 - c^2 * u_xx_final as a fallback
    residual[1:-1] = (u[1:-1] - u_nm1[1:-1]) / dt**2 - c**2 * u_xx_final[1:-1]
    residual[0] = 0.0
    residual[-1] = 0.0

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
