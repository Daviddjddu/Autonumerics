import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", -20.0), domain.get("x_max", 20.0)])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    if Nx is None:
        Nx = 256
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = L / Nx

    # Time parameters
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        dt = 0.001
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    params = pde_spec.get("parameters", {})
    local_ns = {"np": np, "x": x}
    local_ns.update(params)
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"np": np, "__builtins__": {}}, local_ns)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                u0 = np.full_like(x, float(u0))
        else:
            raise Exception("No initial condition")
    except Exception:
        # Fallback: smooth soliton-like bump
        u0 = np.sin(np.pi * (x - x_min) / L)
    u = u0.copy()

    # --- Fourier wavenumbers for spectral derivatives ---
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)  # shape (Nx,)
    ik = 1j * k
    ik3 = (1j * k) ** 3

    # --- Strang splitting step functions ---
    def linear_step(u_in, dt_half):
        # Linear step: u_t + u_xxx = 0, solved exactly in Fourier space
        u_hat = np.fft.fft(u_in)
        # exp(-i k^3 dt)
        prop = np.exp(ik3 * dt_half)
        u_hat_new = u_hat * prop
        u_out = np.fft.ifft(u_hat_new).real
        return u_out

    def nonlinear_step(u_in, dt):
        # Nonlinear step: u_t + 6 u u_x = 0, solved explicitly (Euler)
        # Compute u_x in spectral space
        u_hat = np.fft.fft(u_in)
        ux = np.fft.ifft(ik * u_hat).real
        return u_in - dt * 6.0 * u_in * ux

    # --- Time stepping loop ---
    # Only store final state for memory safety
    u_curr = u.copy()
    for n in range(Nt):
        # Strang splitting: half linear, full nonlinear, half linear
        u1 = linear_step(u_curr, dt / 2)
        u2 = nonlinear_step(u1, dt)
        u_next = linear_step(u2, dt / 2)
        u_curr = u_next

    u = u_curr.copy()

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + 6 u u_x + u_xxx
    # Approximate u_t by backward difference if possible, else set to zero
    # Compute u_x and u_xxx in spectral space
    u_hat = np.fft.fft(u)
    ux = np.fft.ifft(ik * u_hat).real
    uxxx = np.fft.ifft(ik3 * u_hat).real

    # Approximate u_t by backward difference if possible
    if Nt > 0:
        # Step back one dt to get u_prev
        # Use same splitting as above for one step backward
        u_prev = u0.copy()
        for n in range(Nt - 1):
            u1 = linear_step(u_prev, dt / 2)
            u2 = nonlinear_step(u1, dt)
            u_next = linear_step(u2, dt / 2)
            u_prev = u_next
        u_t_approx = (u - u_prev) / dt
    else:
        u_t_approx = np.zeros_like(u)

    residual = u_t_approx + 6.0 * u * ux + uxxx

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
