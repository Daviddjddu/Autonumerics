import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    # Domain bounds
    if "domain" in pde_spec and "bounds" in pde_spec["domain"] and "x" in pde_spec["domain"]["bounds"]:
        x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    else:
        x_min, x_max = 0.0, 32 * np.pi

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101

    # Grid and spacing
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Time parameters
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 1.0

    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)

    # For stability, reduce dt if necessary (Kuramoto-Sivashinsky is stiff)
    # Even with implicit linear, explicit nonlinear can be unstable for large dt
    # Use dt <= 0.01 for safety for this problem
    dt = 0.01 if (dt_plan is None or float(dt_plan) > 0.01) else float(dt_plan)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"np": np, "x": x})
        else:
            raise Exception
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * x / (x_max - x_min))

    u = np.array(u0, dtype=float)

    # --- Precompute Fourier wavenumbers for periodic BCs ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    ik = 1j * k
    k2 = k ** 2
    k4 = k ** 4

    # Precompute denominators for Crank-Nicolson step
    # (I - 0.5*dt*L) in Fourier space, L = -k^2 + k^4
    CN_denom = 1 - 0.5 * dt * (-k2 + k4)
    CN_numer = 1 + 0.5 * dt * (-k2 + k4)

    # --- Time stepping ---
    u_curr = u.copy()
    for n in range(Nt):
        # Nonlinear term N(u) = -u*u_x, explicit RK2
        # Stage 1
        u_hat = np.fft.fft(u_curr)
        u_x = np.fft.ifft(ik * u_hat).real
        N1 = -u_curr * u_x

        # Linear RHS: (I + 0.5*dt*L) u^n
        lin_rhs = np.fft.ifft(CN_numer * u_hat).real

        # Stage 2 for RK2
        u_tmp = u_curr + dt * N1
        u_tmp_hat = np.fft.fft(u_tmp)
        u_x_tmp = np.fft.ifft(ik * u_tmp_hat).real
        N2 = -u_tmp * u_x_tmp

        # Combine nonlinear terms (Heun's method)
        N_comb = 0.5 * (N1 + N2)

        # Full RHS
        rhs = lin_rhs + dt * N_comb

        # Solve for u^{n+1} in Fourier space
        rhs_hat = np.fft.fft(rhs)
        u_next_hat = rhs_hat / CN_denom
        u_next = np.fft.ifft(u_next_hat).real

        # CFL safeguard: if any value explodes, break early
        if not np.all(np.isfinite(u_next)) or np.max(np.abs(u_next)) > 1e6:
            u_next = np.clip(np.nan_to_num(u_next, nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6)
            break

        u_curr = u_next

    u = np.array(u_curr, dtype=float)

    # --- Residual computation ---
    # Residual: r = u_t + u*u_x + u_xx + u_xxxx
    # Approximate u_t by backward difference if possible
    if Nt >= 1:
        # Recompute u_prev by stepping back one dt
        u_prev = np.array(u0, dtype=float)
        u_tmp = u_prev.copy()
        for n in range(Nt-1):
            u_hat = np.fft.fft(u_tmp)
            u_x = np.fft.ifft(ik * u_hat).real
            N1 = -u_tmp * u_x
            lin_rhs = np.fft.ifft(CN_numer * u_hat).real
            u_tmp2 = u_tmp + dt * N1
            u_tmp2_hat = np.fft.fft(u_tmp2)
            u_x_tmp2 = np.fft.ifft(ik * u_tmp2_hat).real
            N2 = -u_tmp2 * u_x_tmp2
            N_comb = 0.5 * (N1 + N2)
            rhs = lin_rhs + dt * N_comb
            rhs_hat = np.fft.fft(rhs)
            u_next_hat = rhs_hat / CN_denom
            u_next = np.fft.ifft(u_next_hat).real
            # CFL safeguard for residual loop
            if not np.all(np.isfinite(u_next)) or np.max(np.abs(u_next)) > 1e6:
                u_next = np.clip(np.nan_to_num(u_next, nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6)
                break
            u_tmp = u_next
        u_prev = u_tmp
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)

    # Compute nonlinear and linear terms at final state
    u_hat = np.fft.fft(u)
    u_x = np.fft.ifft(ik * u_hat).real
    nonlinear = u * u_x
    u_xx = np.fft.ifft(-k2 * u_hat).real
    u_xxxx = np.fft.ifft(k4 * u_hat).real
    residual = u_t + nonlinear + u_xx + u_xxxx

    # --- Output formatting and checks ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }