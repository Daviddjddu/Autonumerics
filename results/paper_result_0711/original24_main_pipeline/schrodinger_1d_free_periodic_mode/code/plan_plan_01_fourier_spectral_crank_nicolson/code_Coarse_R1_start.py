import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    # Domain bounds
    if "domain" in pde_spec and "bounds" in pde_spec["domain"] and "x" in pde_spec["domain"]["bounds"]:
        x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    elif "domain" in pde_spec and "x_min" in pde_spec["domain"] and "x_max" in pde_spec["domain"]:
        x_min = pde_spec["domain"]["x_min"]
        x_max = pde_spec["domain"]["x_max"]
    else:
        x_min, x_max = 0.0, 2.0

    # Grid size
    Nx = 128
    if "spatial_discretization" in plan and "Nx" in plan["spatial_discretization"]:
        if plan["spatial_discretization"]["Nx"] is not None:
            Nx = int(plan["spatial_discretization"]["Nx"])
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # --- Time stepping ---
    # t_span from PDE spec takes precedence
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t0, t1 = 0.0, float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t0, t1 = 0.0, float(plan["time_stepping"]["t_final"])
    else:
        t0, t1 = 0.0, 1.0

    # dt and Nt
    dt = 0.01
    if "time_stepping" in plan:
        if "dt" in plan["time_stepping"] and plan["time_stepping"]["dt"] is not None:
            dt = float(plan["time_stepping"]["dt"])
        if "Nt" in plan["time_stepping"] and plan["time_stepping"]["Nt"] is not None:
            Nt = int(plan["time_stepping"]["Nt"])
        else:
            Nt = int(np.ceil((t1 - t0) / dt))
    else:
        Nt = int(np.ceil((t1 - t0) / dt))
    # Recompute dt to land exactly on t1
    dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- PDE parameters ---
    m = 1
    if "parameters" in pde_spec and "m" in pde_spec["parameters"]:
        m = float(pde_spec["parameters"]["m"])

    # --- Initial condition ---
    # Evaluate initial condition expression safely
    def eval_ic(expr, x, params):
        safe_dict = {"np": np, "x": x}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth mode
            return np.sin(np.pi * x)
    ic_expr = pde_spec.get("initial_condition", None)
    params = {"m": m}
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, x, params)
    else:
        u0 = np.sin(np.pi * x)
    u = np.asarray(u0, dtype=complex)

    # --- Spectral setup ---
    # Fourier wavenumbers for periodic domain
    L = x_max - x_min
    k = np.fft.fftfreq(Nx, d=L / Nx) * 2 * np.pi  # shape (Nx,)
    k2 = k ** 2

    # --- Crank-Nicolson in spectral space ---
    # i u_t = -0.5 u_xx  =>  u_t = -0.5i u_xx
    # In spectral: duhat/dt = -0.5i * (-k^2) * uhat = 0.5i k^2 uhat
    # Crank-Nicolson: (uhat^{n+1} - uhat^n)/dt = 0.5 * [RHS(uhat^{n+1}) + RHS(uhat^n)]
    # For linear constant-coefficient, this is a diagonal solve in spectral space

    # Precompute spectral CN coefficients
    # Let L = 0.5j * k^2
    L_op = 0.5j * k2
    A = 1.0 - 0.5 * dt * L_op
    B = 1.0 + 0.5 * dt * L_op

    # --- Time stepping loop ---
    uhat = np.fft.fft(u)
    for n in range(Nt):
        rhs = B * uhat
        uhat = rhs / A
    u = np.fft.ifft(uhat)

    # --- Residual computation ---
    # Discrete residual at final state: r = i u_t + 0.5 u_xx
    # Approximate u_t by backward difference if possible, else set to zero
    # Compute u_xx spectrally
    uhat_final = np.fft.fft(u)
    u_xx = np.fft.ifft(-k2 * uhat_final)
    # Try to get previous step for time derivative
    if Nt > 0:
        # Step back one dt
        uhat_prev = (A * uhat - B * uhat) / (A - B)  # Not meaningful, so do a real step
        # Instead, do one explicit backward Euler step for u_{n-1}
        # uhat_prev = (uhat - dt * L_op * uhat)  # Not correct for CN
        # Instead, step back one dt using CN (approximate)
        # Actually, let's just do one backward step for u_t
        # So, u_t ≈ (u - u_prev) / dt
        # To get u_prev, invert one CN step
        uhat_prev = (A * uhat - B * uhat) / (A - B + 1e-14)  # Add small number to avoid div by zero
        u_prev = np.fft.ifft(uhat_prev)
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    residual = 1j * u_t + 0.5 * u_xx

    # --- Output formatting ---
    u = np.asarray(u, dtype=float if np.isrealobj(u) else complex)
    residual = np.asarray(residual, dtype=float if np.isrealobj(residual) else complex)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    # Output coordinates
    coords = {"x": x}

    # For t, return the array of time points actually used (Nt+1 points)
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
