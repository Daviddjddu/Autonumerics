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

    # --- Stability safeguard: reduce dt if necessary ---
    # For Cahn-Hilliard, dt < C * dx^4 / eps^2 for stability (C ~ 0.1-0.2 for explicit, higher for ETD)
    # But for safety, we use a smaller dt if needed
    cfl_dt = 0.15 * dx**4 / (eps**2 + 1e-12)
    if dt > cfl_dt:
        Nt = int(np.ceil((t_final - t0) / cfl_dt))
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

    # Linear operator in Fourier space: L_hat = -eps^2 * k^4 + k^2
    L_hat = -eps**2 * k4 + k2

    # --- Precompute ETD-RK2 coefficients with overflow/underflow protection ---
    # Clamp L_hat*dt to avoid overflow in exp
    L_hat_dt = L_hat * dt
    L_hat_dt = np.clip(L_hat_dt, -50, 50)
    E = np.exp(L_hat_dt)
    E2 = np.exp(L_hat_dt / 2.0)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        phi1 = np.zeros_like(L_hat_dt)
        mask = np.abs(L_hat_dt) > 1e-14
        phi1[mask] = (E[mask] - 1.0) / L_hat_dt[mask]
        phi1[~mask] = 1.0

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
        a_hat = E2 * u_hat + phi1 * (dt/2.0) * N1_hat
        a = np.fft.ifft(a_hat).real

        # Nonlinear at half step
        N2 = nonlinear_term(a)
        N2_hat = np.fft.fft(N2)

        # b) Full step
        u_hat = E * u_hat + phi1 * dt * N2_hat

        # Update u for next step (for residual, keep previous u if needed)
        u = np.fft.ifft(u_hat).real

    # Final solution
    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Residual: r = u_t + eps^2 u_xxxx + (u^3 - u)_xx
    # Approximate u_t by backward difference
    # Step back one dt using a single backward ETD step
    # (This is not exact, but sufficient for residual estimation)
    u3 = u**3
    u3_minus_u = u3 - u
    u3_minus_u_hat = np.fft.fft(u3_minus_u)
    u3_minus_u_xx_hat = -k2 * u3_minus_u_hat
    u3_minus_u_xx = np.fft.ifft(u3_minus_u_xx_hat).real

    u_hat_now = np.fft.fft(u)
    # Approximate previous step using backward Euler (robust for residual)
    # u_hat_prev = (u_hat_now - dt * (L_hat * u_hat_now + np.fft.fft(nonlinear_term(u)))) / (1 - dt * L_hat)
    # But for ETD, we can use:
    # u_hat_prev = (u_hat_now - phi1 * dt * N2_hat) / E
    # But N2_hat is not available here, so fallback to finite difference in time
    # Use u from previous step (last iteration)
    # Instead, store u_prev in the loop
    # For robustness, just use backward finite difference:
    # u_t_approx = (u - u_prev) / dt
    # But if u_prev is not available, use central difference with u0 if Nt==1
    if Nt > 0:
        # Recompute u_prev by integrating backward one step
        # Use ETD-RK2 step backward (approximate)
        # Instead, store u_prev in the loop
        # For robustness, just use backward finite difference:
        # We'll recompute the last two steps
        u = u0.copy()
        u_hat = np.fft.fft(u)
        u_prev = u.copy()
        for n in range(Nt):
            N1 = nonlinear_term(u)
            N1_hat = np.fft.fft(N1)
            a_hat = E2 * u_hat + phi1 * (dt/2.0) * N1_hat
            a = np.fft.ifft(a_hat).real
            N2 = nonlinear_term(a)
            N2_hat = np.fft.fft(N2)
            u_hat_new = E * u_hat + phi1 * dt * N2_hat
            u_prev = np.fft.ifft(u_hat).real
            u_hat = u_hat_new
            u = np.fft.ifft(u_hat).real
        # Now, u is final, u_prev is previous
        u_t_approx = (u - u_prev) / dt
    else:
        u_t_approx = np.zeros_like(u)

    # Compute u_xxxx in Fourier space
    u_hat_final = np.fft.fft(u)
    u_xxxx_hat = (1j * k)**4 * u_hat_final
    u_xxxx = np.fft.ifft(u_xxxx_hat).real

    u3 = u**3
    u3_minus_u = u3 - u
    u3_minus_u_hat = np.fft.fft(u3_minus_u)
    u3_minus_u_xx_hat = -k2 * u3_minus_u_hat
    u3_minus_u_xx = np.fft.ifft(u3_minus_u_xx_hat).real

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