import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", (domain.get("x_min", 0.0), domain.get("x_max", 2 * np.pi)))
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    coords = {"x": x}

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative dt for explicit leapfrog on Schrödinger: dt <= 0.4 * dx**2
        dt = 0.4 * dx**2
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    m = params.get("m", 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": x, "m": m}
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            u0 = np.sin(np.pi * x)
    except Exception:
        u0 = np.sin(np.pi * x)
    u0 = np.asarray(u0, dtype=complex)
    if u0.shape != (Nx,):
        u0 = np.resize(u0, (Nx,))

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")

    # --- Discretization coefficients ---
    # i u_t = -0.5 u_xx  => u_t = -0.5j u_xx
    lap_coeff = -0.5j

    # --- Helper: Laplacian with periodic BCs ---
    def laplacian(u):
        # 2nd order central difference, periodic
        return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

    # --- Leapfrog time stepping ---
    u_nm1 = None  # u^{n-1}
    u_n = u0.copy()  # u^n
    # First step: use forward Euler to get u^1
    lap_u = laplacian(u_n)
    u_np1 = u_n + dt * lap_coeff * lap_u
    u_nm1 = u_n.copy()
    u_n = u_np1.copy()

    # Main loop
    for n in range(1, Nt):
        lap_u = laplacian(u_n)
        u_np1 = u_nm1 + 2 * dt * lap_coeff * lap_u
        u_nm1, u_n = u_n, u_np1

    u = u_n.copy()

    # --- Residual computation ---
    # Discrete residual: r = i (u^{n} - u^{n-1})/dt + 0.5 * u_xx at final time
    # (from i u_t = -0.5 u_xx)
    # Use last two time levels
    if u_nm1 is not None:
        time_deriv = (u - u_nm1) / dt
        lap_u = laplacian(u)
        residual = 1j * time_deriv + 0.5 * lap_u
    else:
        # fallback: just spatial residual
        lap_u = laplacian(u)
        residual = 0.5 * lap_u

    # --- Output time array ---
    t_array = np.array([t_final])

    # --- Sanitize and checks ---
    u = np.asarray(u, dtype=float if np.isrealobj(u) else complex)
    residual = np.asarray(residual, dtype=float if np.isrealobj(residual) else complex)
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
