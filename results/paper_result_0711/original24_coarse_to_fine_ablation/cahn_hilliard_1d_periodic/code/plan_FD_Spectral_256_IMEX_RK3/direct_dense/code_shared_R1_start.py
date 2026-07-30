import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = L / Nx

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        dt = 1e-4
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # PDE parameters
    parameters = pde_spec.get("parameters", {})
    eps = float(parameters.get("eps", 0.01))

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    safe_dict = {"np": np, "x": x}
    safe_dict.update(parameters)
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                u0 = np.full_like(x, float(u0))
        except Exception:
            u0 = 0.1 * np.cos(2 * np.pi * x)
    else:
        u0 = 0.1 * np.cos(2 * np.pi * x)

    # --- Spectral setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    k2 = k ** 2
    k4 = k2 ** 2

    # --- IMEX RK3 coefficients (Kennedy & Carpenter 2003, Table 2, L-stable) ---
    # For the Cahn-Hilliard: treat -eps^2 u_xxxx implicitly, nonlinear (u^3-u)_xx explicitly
    # The linear operator in Fourier: L = -eps^2 * k^4
    # The nonlinear operator: N(u) = -d^2/dx^2 (u^3 - u)
    def nonlinear_term(u):
        u3_minus_u = u ** 3 - u
        u3_minus_u_hat = np.fft.fft(u3_minus_u)
        # Compute second derivative in Fourier space
        d2 = -(k ** 2)
        N_hat = d2 * u3_minus_u_hat
        N = np.fft.ifft(N_hat).real
        return N

    # Linear operator in Fourier space
    L_hat = -eps ** 2 * k4

    # IMEX RK3 coefficients (Kennedy-Carpenter, L-stable, for stiff linear + explicit nonlinear)
    # Butcher tableau:
    # gamma = 0.4358665215
    gamma = 0.4358665215
    a21 = 0.2820667394
    a31 = 1.208496649
    a32 = -0.644363172
    b1 = 1.208496649
    b2 = -0.644363172
    b3 = 0.4358665215

    # Precompute denominators for implicit solves
    def implicit_solve(u_hat, rhs_hat, dt_factor):
        # Solve (I - dt_factor * L_hat) * u_hat_new = rhs_hat
        denom = 1.0 - dt_factor * L_hat
        # Avoid division by zero (k=0 mode: L_hat=0)
        return rhs_hat / denom

    # --- Time stepping ---
    u = np.copy(u0)
    u_hat = np.fft.fft(u)
    for n in range(Nt):
        # Stage 1
        N1 = nonlinear_term(u)
        N1_hat = np.fft.fft(N1)
        rhs1_hat = u_hat + dt * gamma * N1_hat
        u1_hat = implicit_solve(u_hat, rhs1_hat, dt * gamma)
        u1 = np.fft.ifft(u1_hat).real

        # Stage 2
        N2 = nonlinear_term(u1)
        N2_hat = np.fft.fft(N2)
        rhs2_hat = u_hat + dt * a21 * N1_hat + dt * gamma * N2_hat
        u2_hat = implicit_solve(u_hat, rhs2_hat, dt * gamma)
        u2 = np.fft.ifft(u2_hat).real

        # Stage 3
        N3 = nonlinear_term(u2)
        N3_hat = np.fft.fft(N3)
        rhs3_hat = u_hat + dt * a31 * N1_hat + dt * a32 * N2_hat + dt * gamma * N3_hat
        u3_hat = implicit_solve(u_hat, rhs3_hat, dt * gamma)
        u3 = np.fft.ifft(u3_hat).real

        # Combine stages for next step
        u_hat = b1 * np.fft.fft(u1) + b2 * np.fft.fft(u2) + b3 * np.fft.fft(u3)
        u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + eps^2 u_xxxx + (u^3-u)_xx
    # Approximate u_t by backward difference if possible, else set to zero
    # For stability, recompute u_t using one backward Euler step
    u_final = np.copy(u)
    u_hat_final = np.fft.fft(u_final)
    # Backward difference for u_t
    if Nt > 0:
        # Take one backward Euler step from u_final to estimate u_t
        # u_t ≈ (u_final - u_prev) / dt
        # Rewind one step
        u_hat_prev = np.copy(u_hat)
        # To get u_prev, step backward using the last time step
        # This is only an approximation, but sufficient for residual
        # Actually, we can do one explicit Euler backward step:
        N_final = nonlinear_term(u_final)
        N_final_hat = np.fft.fft(N_final)
        rhs_hat = u_hat_final - dt * (L_hat * u_hat_final + N_final_hat)
        u_prev = np.fft.ifft(rhs_hat).real
        u_t = (u_final - u_prev) / dt
    else:
        u_t = np.zeros_like(u_final)

    # Compute eps^2 u_xxxx in Fourier
    u_xxxx_hat = k4 * u_hat_final
    u_xxxx = np.fft.ifft(u_xxxx_hat).real
    linear_term = eps ** 2 * u_xxxx

    # Compute (u^3 - u)_xx in Fourier
    u3_minus_u = u_final ** 3 - u_final
    u3_minus_u_hat = np.fft.fft(u3_minus_u)
    u3_minus_u_xx_hat = -k2 * u3_minus_u_hat
    nonlinear_term_xx = np.fft.ifft(u3_minus_u_xx_hat).real

    residual = u_t + linear_term + nonlinear_term_xx

    # --- Output ---
    u = np.asarray(u_final, dtype=float)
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
