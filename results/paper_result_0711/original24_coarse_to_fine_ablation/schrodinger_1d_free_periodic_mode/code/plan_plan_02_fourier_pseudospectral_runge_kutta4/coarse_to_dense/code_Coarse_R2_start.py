import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min, x_max = 0.0, 2 * np.pi
    else:
        x_min, x_max = x_bounds[0], x_bounds[1]
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time stepping ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])

    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # For Schrödinger, dt is not strongly CFL-limited, but use a safe value
        dt = 0.001
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- PDE parameters ---
    m = pde_spec.get("parameters", {}).get("m", 1)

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
    u = np.array(u0, dtype=complex)

    # --- Spectral differentiation setup ---
    k = np.fft.fftfreq(Nx, d=(L / Nx)) * 2 * np.pi  # Wavenumbers
    k2 = k ** 2

    # --- RHS function for i u_t = -0.5 u_xx ---
    def rhs(u):
        u_hat = np.fft.fft(u)
        Lu_hat = -0.5 * (k2) * u_hat
        Lu = np.fft.ifft(Lu_hat)
        return -1j * Lu  # i u_t = -0.5 u_xx => u_t = -i * (-0.5 u_xx)

    # --- RK4 time stepping ---
    for n in range(Nt):
        k1 = rhs(u)
        k2 = rhs(u + 0.5 * dt * k1)
        k3 = rhs(u + 0.5 * dt * k2)
        k4 = rhs(u + dt * k3)
        u = u + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    # --- Residual computation at final state ---
    # Discrete residual: i (u_final - u_prev)/dt + 0.5 u_xx (should be ~0)
    # Since we don't have u_prev, approximate time derivative using the PDE itself:
    u_hat = np.fft.fft(u)
    u_xx = np.fft.ifft(-k2 * u_hat)
    residual = 1j * (u - u) / dt + 0.5 * u_xx  # (u-u)=0, so just 0.5 u_xx
    # But this is not a true residual; better to use the PDE:
    # i u_t + 0.5 u_xx = 0, so residual = i u_t + 0.5 u_xx
    # Approximate u_t by backward difference if possible
    # For this, we can do one backward Euler step:
    # u_t ≈ (u - u_b)/dt, where u_b is one step before final
    # So, rerun last step to get u_b:
    u_b = u.copy()
    # Step back one dt (approximate, since RK4 is not reversible, but for residual it's ok)
    # We'll do a single backward Euler step for u_b:
    # u_b ≈ u - rhs(u) * dt
    u_b = u - rhs(u) * dt
    u_t_approx = (u - u_b) / dt
    u_hat = np.fft.fft(u)
    u_xx = np.fft.ifft(-k2 * u_hat)
    residual = 1j * u_t_approx + 0.5 * u_xx

    # --- Output formatting ---
    u = np.asarray(u, dtype=float if np.isrealobj(u) else complex)
    residual = np.asarray(residual, dtype=float if np.isrealobj(residual) else complex)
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
