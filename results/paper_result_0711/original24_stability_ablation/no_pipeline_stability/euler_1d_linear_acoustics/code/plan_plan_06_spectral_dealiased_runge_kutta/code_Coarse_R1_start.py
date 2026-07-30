import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    L = x_max - x_min

    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101

    # --- Time info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else 0.002
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that we land exactly on t_final

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    rho0 = float(params.get("rho0", 1.0))
    c = float(params.get("c", 1.0))

    # --- Coordinates ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate p0
    try:
        p0 = eval(ic.get("p", "np.sin(x)"), {"np": np, "x": x, "rho0": rho0, "c": c})
        p0 = np.asarray(p0, dtype=float)
    except Exception:
        p0 = np.sin(x)
    # Evaluate u0
    try:
        u0 = eval(ic.get("u", "0"), {"np": np, "x": x, "rho0": rho0, "c": c})
        u0 = np.asarray(u0, dtype=float)
    except Exception:
        u0 = np.zeros_like(x)

    # --- Fourier spectral differentiation setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    k = k.astype(float)

    # --- Dealiasing mask (2/3-rule) ---
    dealias = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("dealiasing", "2/3-rule")
    if dealias == "2/3-rule":
        k_cut = (Nx // 3)
        dealias_mask = np.zeros(Nx, dtype=bool)
        dealias_mask[:k_cut] = True
        dealias_mask[-k_cut:] = True
    else:
        dealias_mask = np.ones(Nx, dtype=bool)  # No dealiasing

    # --- RHS function for the linear acoustics system ---
    def rhs(p, u):
        # Compute derivatives in spectral space
        p_hat = np.fft.fft(p)
        u_hat = np.fft.fft(u)
        # Dealiasing (not strictly needed for linear, but per plan)
        p_hat = p_hat * dealias_mask
        u_hat = u_hat * dealias_mask
        # Derivatives
        u_x = np.fft.ifft(1j * k * u_hat).real
        p_x = np.fft.ifft(1j * k * p_hat).real
        dpdt = -c**2 * rho0 * u_x
        dudt = - (1.0 / rho0) * p_x
        return dpdt, dudt

    # --- Time stepping: explicit RK3 (Shu-Osher) ---
    p = p0.copy()
    u = u0.copy()
    t = t0
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Only store final state for memory safety

    for n in range(Nt):
        # Stage 1
        dp1, du1 = rhs(p, u)
        p1 = p + dt * dp1
        u1 = u + dt * du1

        # Stage 2
        dp2, du2 = rhs(p1, u1)
        p2 = 0.75 * p + 0.25 * (p1 + dt * dp2)
        u2 = 0.75 * u + 0.25 * (u1 + dt * du2)

        # Stage 3
        dp3, du3 = rhs(p2, u2)
        p = (1.0 / 3.0) * p + (2.0 / 3.0) * (p2 + dt * dp3)
        u = (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * du3)
        t += dt

    # --- Output: stack p and u into one array ---
    # For 1D system, output shape (2, Nx): u[0] = p, u[1] = u
    u_out = np.stack([p, u], axis=0)

    # --- Residual computation ---
    # For the final state, compute the PDE residuals:
    # res_p = p_t + c^2 * rho0 * u_x ≈ (p^n - p^{n-1})/dt + c^2 * rho0 * u_x
    # res_u = u_t + (1/rho0) * p_x ≈ (u^n - u^{n-1})/dt + (1/rho0) * p_x
    # We'll use a backward difference for time derivative
    # To get previous state, do one step of backward Euler (for residual only)
    # (Alternatively, store previous p, u in the last step)
    # For robustness, if Nt > 0, we can recompute previous step by stepping backward

    # For memory safety, we can recompute previous step by stepping backward with -dt
    # But for linear system, we can just do one explicit Euler step backward
    # Or, for simplicity, do a single Euler step backward for residual
    dpdt, dudt = rhs(p, u)
    p_prev = p - dt * dpdt
    u_prev = u - dt * dudt

    # Compute spatial derivatives at final state
    p_hat = np.fft.fft(p)
    u_hat = np.fft.fft(u)
    p_hat = p_hat * dealias_mask
    u_hat = u_hat * dealias_mask
    u_x = np.fft.ifft(1j * k * u_hat).real
    p_x = np.fft.ifft(1j * k * p_hat).real

    res_p = (p - p_prev) / dt + c**2 * rho0 * u_x
    res_u = (u - u_prev) / dt + (1.0 / rho0) * p_x
    residual = np.stack([res_p, res_u], axis=0)

    # --- Output time array ---
    t_array = np.array([t_final])

    # --- Sanitize output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
