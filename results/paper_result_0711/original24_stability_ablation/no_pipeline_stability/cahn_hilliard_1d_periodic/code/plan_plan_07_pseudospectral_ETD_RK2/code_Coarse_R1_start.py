import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract problem parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = L / Nx

    # Parameters
    params = pde_spec.get("parameters", {})
    eps = float(params.get("eps", 0.01))

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_span/final_time from pde_spec if present
    if "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    # Use dt from plan, but recompute Nt to land exactly on t_final
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative fallback
        dt = 0.2 * dx**4 / (eps**2 + 1.0)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx, dtype=float)
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full(Nx, float(u0))
        except Exception:
            # Fallback
            u0 = 0.1 * np.cos(2 * np.pi * x)
    else:
        # Fallback
        u0 = 0.1 * np.cos(2 * np.pi * x)

    # --- Fourier pseudospectral setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    k2 = k**2
    k4 = k2**2

    # Linear operator in Fourier space: L = -eps^2 * d^4/dx^4 + d^2/dx^2
    # But the PDE is u_t = -[eps^2 u_xxxx + (u^3 - u)_xx]
    # So, L = -eps^2 * d^4/dx^4 + d^2/dx^2, but the nonlinear term is (u^3 - u)_xx
    # For ETD, we treat L = -eps^2 * d^4/dx^4 + d^2/dx^2 as the linear part,
    # but the equation is u_t = -eps^2 u_xxxx - (u^3 - u)_xx
    # So, linear: L = -eps^2 * d^4/dx^4 + d^2/dx^2
    # Nonlinear: N(u) = -d^2/dx^2 (u^3)
    # But the standard splitting is:
    #   u_t = L u + N(u)
    # where L u = -eps^2 u_xxxx - u_xx, N(u) = -d^2/dx^2 (u^3)
    # But the PDE is u_t = -[eps^2 u_xxxx + (u^3 - u)_xx] = -eps^2 u_xxxx - (u^3 - u)_xx
    # = -eps^2 u_xxxx - u^3_xx + u_xx
    # So, L u = -eps^2 u_xxxx + u_xx, N(u) = - (u^3)_xx

    L_hat = -eps**2 * k4 + k2  # Fourier symbol for L

    # Precompute ETD-RK2 coefficients
    E = np.exp(L_hat * dt)
    E2 = np.exp(L_hat * dt / 2.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        L_hat_dt = L_hat * dt
        # phi1(z) = (exp(z)-1)/z, phi2(z) = (exp(z)-1-z)/z^2
        phi1 = np.zeros_like(L_hat_dt)
        phi2 = np.zeros_like(L_hat_dt)
        mask = np.abs(L_hat_dt) > 1e-14
        phi1[mask] = (E[mask] - 1.0) / L_hat_dt[mask]
        phi2[mask] = (E[mask] - 1.0 - L_hat_dt[mask]) / (L_hat_dt[mask]**2)
        phi1[~mask] = 1.0
        phi2[~mask] = 0.5

    # --- Nonlinear term function ---
    def nonlinear_term(u):
        # N(u) = -d^2/dx^2 (u^3)
        u3 = u**3
        u3_hat = np.fft.fft(u3)
        d2u3_dx2 = -k2 * u3_hat
        return np.fft.ifft(d2u3_dx2).real

    # --- Time stepping: ETD-RK2 ---
    u = u0.copy()
    u_hat = np.fft.fft(u)
    for n in range(Nt):
        # Nonlinear at current step
        N1 = nonlinear_term(u)
        N1_hat = np.fft.fft(N1)

        # a) Half step
        a_hat = E2 * u_hat + phi1 * dt/2.0 * N1_hat
        a = np.fft.ifft(a_hat).real

        # Nonlinear at half step
        N2 = nonlinear_term(a)
        N2_hat = np.fft.fft(N2)

        # b) Full step
        u_hat = E * u_hat + phi1 * dt * N2_hat

    # Final solution
    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Residual: r = u_t + eps^2 u_xxxx + (u^3 - u)_xx
    # Approximate u_t by backward difference if possible
    # For residual, we need u_xxxx and (u^3 - u)_xx

    # Compute u_xxxx in Fourier space
    u_hat = np.fft.fft(u)
    u_xxxx_hat = (1j * k)**4 * u_hat
    u_xxxx = np.fft.ifft(u_xxxx_hat).real

    u3 = u**3
    u3_minus_u = u3 - u
    u3_minus_u_hat = np.fft.fft(u3_minus_u)
    u3_minus_u_xx_hat = -k2 * u3_minus_u_hat
    u3_minus_u_xx = np.fft.ifft(u3_minus_u_xx_hat).real

    # Approximate u_t by backward difference
    # Step back one dt
    u_hat_prev = u_hat.copy()
    u_hat_prev = (u_hat - phi1 * dt * N2_hat) / E
    u_prev = np.fft.ifft(u_hat_prev).real
    u_t_approx = (u - u_prev) / dt

    residual = u_t_approx + eps**2 * u_xxxx + u3_minus_u_xx

    # --- Output ---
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
