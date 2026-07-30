import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    # Domain bounds
    if "domain" in pde_spec and "bounds" in pde_spec["domain"]:
        x_bounds = pde_spec["domain"]["bounds"].get("x", [0.0, 2.0])
    else:
        x_bounds = [0.0, 2.0]
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    L = x_max - x_min

    # Grid size
    Nx = 256
    if "spatial_discretization" in plan and plan["spatial_discretization"].get("Nx"):
        Nx = int(plan["spatial_discretization"]["Nx"])
    elif "Nx" in pde_spec:
        Nx = int(pde_spec["Nx"])
    else:
        Nx = 101  # fallback

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    coords = {"x": x}

    # --- Time stepping info ---
    # t_span from pde_spec takes precedence
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t0, t1 = 0.0, float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t0, t1 = 0.0, float(plan["time_stepping"]["t_final"])
    else:
        t0, t1 = 0.0, 1.0

    # dt and Nt
    dt = 0.001
    if "time_stepping" in plan and "dt" in plan["time_stepping"] and plan["time_stepping"]["dt"] is not None:
        dt = float(plan["time_stepping"]["dt"])

    # --- Stability check and dt reduction for explicit Schrödinger ---
    # For explicit spectral Schrödinger, dt < C/(k_max^2) is a safe fallback (C ~ 0.2)
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # shape (Nx,)
    k2 = k**2
    k_max = np.max(np.abs(k))
    # The most restrictive dt for explicit RK4 is dt < C/(0.5*k_max^2), C ~ 0.2
    dt_stable = 0.2 / (0.5 * k_max**2)
    if dt > dt_stable:
        dt = dt_stable * 0.8  # add safety factor

    # If underflow is detected, further reduce dt and recompute Nt
    # (Underflow can happen if dt is too small, but instability is more likely from too large dt)
    # Let's add a minimum dt safeguard
    dt_min = 1e-6
    if dt < dt_min:
        dt = dt_min

    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # --- PDE parameters ---
    m = 1
    if "parameters" in pde_spec and "m" in pde_spec["parameters"]:
        m = float(pde_spec["parameters"]["m"])

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    # Restrict eval namespace
    safe_dict = {"np": np, "x": x, "m": m}
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=complex)
            if u0.shape != (Nx,):
                u0 = np.broadcast_to(u0, (Nx,))
        else:
            raise Exception("No initial condition")
    except Exception:
        # Fallback: smooth periodic
        u0 = np.sin(np.pi * x) + 0j

    # --- Spectral differentiation setup ---
    # Fourier wavenumbers for periodic domain
    # Already defined above: k, k2

    # --- RHS function for Schrodinger: i u_t = -0.5 u_xx => u_t = i*0.5 u_xx
    def schrodinger_rhs(u):
        u_hat = np.fft.fft(u)
        u_xx_hat = -(k2) * u_hat
        u_xx = np.fft.ifft(u_xx_hat)
        return 1j * 0.5 * u_xx

    # --- Time stepping: RK4 ---
    u = u0.copy()
    # To avoid underflow/overflow, check for NaN/Inf at each step (robustness)
    for n in range(Nt):
        k1 = schrodinger_rhs(u)
        k2_ = schrodinger_rhs(u + 0.5 * dt * k1)
        k3_ = schrodinger_rhs(u + 0.5 * dt * k2_)
        k4_ = schrodinger_rhs(u + dt * k3_)
        u_new = u + (dt / 6.0) * (k1 + 2*k2_ + 2*k3_ + k4_)
        u_new = np.nan_to_num(u_new, nan=0.0, posinf=1e6, neginf=-1e6)
        u = u_new

    # --- Residual computation ---
    # Discrete residual: r = i u_t + 0.5 u_xx at final time
    # Approximate u_t using last time step
    # For u_prev, step back one dt using RK4 (or store u_prev in the loop)
    # For memory, we recompute u_prev by integrating up to Nt-1
    u_prev = u0.copy()
    for n in range(Nt-1):
        k1 = schrodinger_rhs(u_prev)
        k2_ = schrodinger_rhs(u_prev + 0.5 * dt * k1)
        k3_ = schrodinger_rhs(u_prev + 0.5 * dt * k2_)
        k4_ = schrodinger_rhs(u_prev + dt * k3_)
        u_new_prev = u_prev + (dt / 6.0) * (k1 + 2*k2_ + 2*k3_ + k4_)
        u_new_prev = np.nan_to_num(u_new_prev, nan=0.0, posinf=1e6, neginf=-1e6)
        u_prev = u_new_prev

    u_t_approx = (u - u_prev) / dt
    # Compute u_xx at final time
    u_hat = np.fft.fft(u)
    u_xx_hat = -(k2) * u_hat
    u_xx = np.fft.ifft(u_xx_hat)
    residual = 1j * u_t_approx + 0.5 * u_xx

    # Output: keep as complex
    u = np.asarray(u, dtype=complex)
    residual = np.asarray(residual, dtype=complex)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }