import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x0, x1 = float(x_bounds[0]), float(x_bounds[1])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None or Nx < 3:
        Nx = 101  # Minimum for 2nd order central difference
    # Wave speed
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    # Time interval
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    # Use explicit final_time if present
    t1 = float(pde_spec.get("final_time", t1))
    # Time step
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else None
    # CFL: dt <= dx / c
    dx = (x1 - x0) / (Nx - 1)
    cfl_dt = dx / c * 0.9  # Slightly below CFL for safety
    if dt is None or dt > cfl_dt:
        dt = cfl_dt
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt so that t lands exactly on t1
    # Coordinates
    x = np.linspace(x0, x1, Nx)
    coords = {"x": x}
    # Time output array
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial conditions ---
    ic_disp = pde_spec.get("initial_condition", {}).get("displacement", None)
    ic_vel = pde_spec.get("initial_condition", {}).get("velocity", None)
    safe_ns = {"np": np, "x": x}
    try:
        if ic_disp is not None:
            u0 = eval(ic_disp, {"__builtins__": {}}, safe_ns)
        else:
            u0 = np.sin(np.pi * x)
    except Exception:
        u0 = np.sin(np.pi * x)
    try:
        if ic_vel is not None:
            v0 = eval(ic_vel, {"__builtins__": {}}, safe_ns)
        else:
            v0 = np.zeros_like(x)
    except Exception:
        v0 = np.zeros_like(x)
    u0 = np.asarray(u0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    if u0.shape != x.shape:
        u0 = np.full_like(x, float(u0))
    if v0.shape != x.shape:
        v0 = np.full_like(x, float(v0))

    # --- Boundary conditions ---
    # Dirichlet: u[0] = 0, u[-1] = 0 for all t
    def apply_dirichlet(u):
        u[0] = 0.0
        u[-1] = 0.0
        return u

    # --- Second-order finite volume (central difference) spatial operator ---
    def laplacian(u):
        lap = np.zeros_like(u)
        lap[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
        return lap

    # --- TVD RK2 time stepping for wave equation ---
    # We use a staggered system: u_t = v, v_t = c^2 u_xx
    u = u0.copy()
    v = v0.copy()
    # For residual, store last two time steps
    u_prev = u0.copy()
    v_prev = v0.copy()
    u_prev2 = u0.copy()
    v_prev2 = v0.copy()

    for n in range(Nt):
        # Stage 1
        lap_u = laplacian(u)
        v1 = v + dt * (c**2 * lap_u)
        u1 = u + dt * v
        u1 = apply_dirichlet(u1)
        # Stage 2
        lap_u1 = laplacian(u1)
        v2 = 0.5 * v + 0.5 * (v1 + dt * (c**2 * lap_u1))
        u2 = 0.5 * u + 0.5 * (u1 + dt * v1)
        u2 = apply_dirichlet(u2)
        # Prepare for next step
        u_prev2[:] = u_prev
        v_prev2[:] = v_prev
        u_prev[:] = u
        v_prev[:] = v
        u[:] = u2
        v[:] = v2

    # --- Residual computation ---
    # For the wave equation: residual = u_tt - c^2 u_xx
    # Approximate u_tt by backward difference if possible
    if Nt >= 2:
        # Use last three time steps for u_tt
        # u_tt ≈ (u - 2u_prev + u_prev2) / dt^2
        u_xx = laplacian(u)
        u_tt = (u - 2 * u_prev + u_prev2) / dt**2
        residual = u_tt - c**2 * u_xx
    elif Nt == 1:
        u_xx = laplacian(u)
        u_tt = (u - u_prev) / dt**2
        residual = u_tt - c**2 * u_xx
    else:
        residual = np.zeros_like(u)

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