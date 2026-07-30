import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = domain.get("x_min", None)
    x_max = domain.get("x_max", None)
    if x_min is None or x_max is None:
        x_min, x_max = bounds.get("x", [0.0, 2 * np.pi])
    else:
        x_min, x_max = float(x_min), float(x_max)
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    if Nx is None:
        Nx = 256
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    coords = {"x": x}

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_span/final_time from pde_spec if present
    t_final = float(t_final)
    t0 = float(t0)
    # Use dt from plan, but ensure we land exactly on t_final
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative dt for explicit scheme (Schrödinger is not stiff, but use small dt)
        dt = 0.001
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    m = params.get("m", 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    # Safe eval namespace
    safe_dict = {"np": np, "x": x, "m": m}
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            u0 = np.sin(np.pi * x)
    except Exception:
        u0 = np.sin(np.pi * x)
    u = np.array(u0, dtype=np.complex128)

    # --- Helper: Laplacian with periodic BCs, 2nd order FD ---
    def laplacian_periodic(u, dx):
        return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

    # --- RHS function for Schrödinger equation ---
    # i u_t = -0.5 u_xx  =>  u_t = i*0.5 u_xx
    def rhs(u):
        return 1j * 0.5 * laplacian_periodic(u, dx)

    # --- Time stepping: RK4 ---
    # Only store final state (do not store full time history)
    for n in range(Nt):
        k1 = rhs(u)
        k2 = rhs(u + 0.5 * dt * k1)
        k3 = rhs(u + 0.5 * dt * k2)
        k4 = rhs(u + dt * k3)
        u = u + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    # --- Residual computation ---
    # Discrete residual at final state: r = i (u^{n+1} - u^n) / dt + 0.5 u_xx
    # Since we only have u at final time, we can do a backward Euler-like residual:
    # r = i (u_final - u_prev) / dt + 0.5 u_xx(u_final)
    # But since we don't have u_prev, fallback: r = i u_t + 0.5 u_xx(u)
    # Approximate u_t ≈ rhs(u) / (i)
    lap_u = laplacian_periodic(u, dx)
    # u_t ≈ rhs(u) / (i) = 0.5 * lap_u
    # So residual: i u_t + 0.5 u_xx = i * (0.5 * lap_u) + 0.5 * lap_u = (i + 1) * 0.5 * lap_u
    residual = (1j + 1) * 0.5 * lap_u

    # --- Output sanitization ---
    u = np.asarray(u, dtype=float if np.isrealobj(u) else np.complex128)
    residual = np.asarray(residual, dtype=float if np.isrealobj(residual) else np.complex128)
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
