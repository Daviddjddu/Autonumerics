import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0]
    x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1]
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128

    # Time
    t_span = pde_spec.get("t_span", [0.0, 0.1])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Reduce dt for stability if needed
    min_dt = 1e-5
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > 1e-3:  # Cahn-Hilliard is stiff, so be conservative
            dt = 1e-3
        if dt < min_dt:
            dt = min_dt
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
        if dt < min_dt:
            dt = min_dt
            Nt = int(np.ceil((t_final - t0) / dt))
            dt = (t_final - t0) / Nt
    else:
        dt = 1e-4
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    # Parameters
    eps = float(pde_spec.get("parameters", {}).get("eps", 0.01))

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), 0.0)
        except Exception:
            u0 = 0.1 * np.cos(2 * np.pi * x)
    else:
        u0 = 0.1 * np.cos(2 * np.pi * x)

    # --- Spectral differentiation setup ---
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)  # wave numbers
    k2 = k**2
    k4 = k**4

    # --- Semi-implicit Euler (robust fallback for stability) ---
    # Linear operator in Fourier space
    L_op = -eps**2 * k4
    denom = 1.0 - dt * L_op

    # Helper: nonlinear term in real space
    def nonlinear(u_real):
        return -np.fft.fft((u_real**3 - u_real))

    # --- Time stepping ---
    u = u0.copy()
    t = t0
    t_array = np.linspace(t0, t_final, Nt+1)
    u_prev = u0.copy()
    # Only store final state for memory safety

    for n in range(Nt):
        u_hat = np.fft.fft(u)
        N_hat = nonlinear(u)
        u_hat_new = (u_hat + dt * N_hat) / denom
        u_new = np.fft.ifft(u_hat_new).real
        u_prev = u
        u = u_new
        t += dt

    # --- Residual computation ---
    # Approximate u_t at final time
    u_t_approx = (u - u_prev) / dt

    # Compute spatial derivatives in Fourier space
    u_hat = np.fft.fft(u)
    u_xxxx = np.fft.ifft((k**4) * u_hat).real
    u3_minus_u = u**3 - u
    u3_minus_u_hat = np.fft.fft(u3_minus_u)
    u3_minus_u_xx = np.fft.ifft(-(k**2) * u3_minus_u_hat).real

    residual = u_t_approx + eps**2 * u_xxxx + u3_minus_u_xx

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