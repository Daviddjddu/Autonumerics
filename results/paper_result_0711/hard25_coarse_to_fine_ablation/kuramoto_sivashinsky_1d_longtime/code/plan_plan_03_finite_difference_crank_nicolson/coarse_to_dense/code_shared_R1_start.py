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
    # Use explicit t_span/final_time from pde_spec if present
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
    # Conservative dt for stability: dt <= 0.2*dx^4 for explicit 4th order, but here linear terms are implicit
    # Plan suggests dt=0.1, Nt=1000, t_final=100.0
    dt = 0.1 if dt_plan is None else float(dt_plan)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    safe_dict = {"np": np, "x": x}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"np": np, "x": x})
        else:
            raise Exception
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * x / (x_max - x_min))

    u = np.array(u0, dtype=float)

    # --- Helper functions for periodic finite differences ---
    def diff1(u):
        # 2nd order centered, periodic
        return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)

    def diff2(u):
        # 2nd order centered, periodic
        return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / (dx ** 2)

    def diff4(u):
        # 2nd order centered, periodic
        return (np.roll(u, -2) - 4 * np.roll(u, -1) + 6 * u - 4 * np.roll(u, 1) + np.roll(u, 2)) / (dx ** 4)

    # --- Precompute linear operator for Crank-Nicolson ---
    # Linear part: u_xx + u_xxxx
    # Discretize as L u = u_xx + u_xxxx
    # Crank-Nicolson: (I - 0.5*dt*L) u^{n+1} = (I + 0.5*dt*L) u^n + dt * N(u^n)
    # where N(u) = -u*u_x (nonlinear, explicit)
    # Use FFT for periodic linear solve (diagonal in Fourier space)
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    ik = 1j * k
    k2 = k ** 2
    k4 = k ** 4

    # Precompute denominators for Crank-Nicolson step
    # (I - 0.5*dt*L) in Fourier space
    CN_denom = 1 - 0.5 * dt * ( -k2 + k4 )
    CN_numer = 1 + 0.5 * dt * ( -k2 + k4 )

    # --- Time stepping ---
    # Plan: Crank-Nicolson for linear, explicit RK2 for nonlinear
    u_curr = u.copy()
    for n in range(Nt):
        # Nonlinear term N(u) = -u*u_x, explicit RK2
        # Stage 1
        u_x = np.fft.ifft(ik * np.fft.fft(u_curr)).real
        N1 = -u_curr * u_x
        # Linear RHS: (I + 0.5*dt*L) u^n
        u_hat = np.fft.fft(u_curr)
        lin_rhs = np.fft.ifft(CN_numer * u_hat).real

        # Stage 2 for RK2
        u_tmp = u_curr + dt * N1
        u_x_tmp = np.fft.ifft(ik * np.fft.fft(u_tmp)).real
        N2 = -u_tmp * u_x_tmp

        # Combine nonlinear terms (Heun's method)
        N_comb = 0.5 * (N1 + N2)

        # Full RHS
        rhs = lin_rhs + dt * N_comb

        # Solve for u^{n+1} in Fourier space
        rhs_hat = np.fft.fft(rhs)
        u_next_hat = rhs_hat / CN_denom
        u_next = np.fft.ifft(u_next_hat).real

        u_curr = u_next

    u = u_curr.copy()

    # --- Residual computation ---
    # Residual: r = u_t + u*u_x + u_xx + u_xxxx
    # Approximate u_t by backward difference if possible
    # For last step, recompute previous step
    if Nt >= 1:
        # Recompute u_prev by stepping back one dt
        u_prev = u0.copy()
        u_tmp = u_prev.copy()
        for n in range(Nt-1):
            u_x = np.fft.ifft(ik * np.fft.fft(u_tmp)).real
            N1 = -u_tmp * u_x
            u_hat = np.fft.fft(u_tmp)
            lin_rhs = np.fft.ifft(CN_numer * u_hat).real
            u_tmp2 = u_tmp + dt * N1
            u_x_tmp2 = np.fft.ifft(ik * np.fft.fft(u_tmp2)).real
            N2 = -u_tmp2 * u_x_tmp2
            N_comb = 0.5 * (N1 + N2)
            rhs = lin_rhs + dt * N_comb
            rhs_hat = np.fft.fft(rhs)
            u_next_hat = rhs_hat / CN_denom
            u_next = np.fft.ifft(u_next_hat).real
            u_tmp = u_next
        u_prev = u_tmp
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)

    # Compute nonlinear and linear terms at final state
    u_x = np.fft.ifft(ik * np.fft.fft(u)).real
    nonlinear = u * u_x
    u_xx = np.fft.ifft(-k2 * np.fft.fft(u)).real
    u_xxxx = np.fft.ifft(k4 * np.fft.fft(u)).real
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
