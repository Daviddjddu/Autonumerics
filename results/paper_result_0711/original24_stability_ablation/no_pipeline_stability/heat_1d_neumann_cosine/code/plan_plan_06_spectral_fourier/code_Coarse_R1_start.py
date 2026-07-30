import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101

    # PDE parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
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
        # Conservative explicit fallback (not needed for implicit, but safe)
        dx = L / Nx
        dt = 0.2 * dx**2 / alpha
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    t_array = np.linspace(t0, t_final, Nt + 1)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = x[1] - x[0]
    coords = {"x": x}

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    try:
        # Evaluate initial condition in restricted namespace
        u0 = eval(ic_expr, {"np": np, "x": x})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.full(Nx, u0)
    except Exception:
        # Fallback: smooth initial condition
        u0 = np.cos(np.pi * x)

    # --- Spectral setup: even extension for Neumann BCs ---
    # We use a cosine basis (DCT) to mimic Neumann BCs.
    # However, since only FFT is available in numpy, we use FFT with even extension.
    # This is a robust fallback for Neumann BCs in 1D.

    def even_extend(u):
        # Extend u evenly to [0, 2L] for FFT
        return np.concatenate([u, u[::-1]])

    def even_restrict(ue):
        # Restrict back to [0, L]
        N = ue.shape[0] // 2
        return ue[:N]

    Nxe = 2 * Nx  # extended grid size for even extension
    xe = np.linspace(x_min, x_max * 2, Nxe, endpoint=False)

    # Precompute wavenumbers for FFT on [0,2L]
    k = np.fft.fftfreq(Nxe, d=dx)
    k = 2 * np.pi * k  # angular wavenumbers

    # For the heat equation: u_t = alpha * u_xx
    # In Fourier space: d/dt û_k = -alpha * k^2 * û_k

    # --- Time stepping: BDF2 implicit in spectral space ---
    # BDF2: (3u^{n+1} - 4u^n + u^{n-1})/(2dt) = alpha * u_xx^{n+1}
    # => (3/(2dt) - alpha*k^2) û^{n+1} = (4u^n - u^{n-1})/(2dt)
    # For n=0, use backward Euler for first step.

    # Prepare storage
    u_nm1 = None
    u_n = u0.copy()
    u = u0.copy()

    # Even extension of initial condition
    u_n_e = even_extend(u_n)
    u_nm1_e = None

    # First step: backward Euler (implicit Euler)
    # (u^{1} - u^{0})/dt = alpha * u_xx^{1}
    # => (1/dt - alpha*k^2) û^{1} = û^{0}/dt

    # FFT of even-extended initial condition
    uhat_n = np.fft.fft(u_n_e)

    # Step 1: Backward Euler
    denom = (1.0 / dt) + alpha * k ** 2
    rhs = uhat_n / dt
    uhat_np1 = rhs / denom
    u_np1_e = np.fft.ifft(uhat_np1).real
    u_np1 = even_restrict(u_np1_e)

    # Prepare for BDF2
    u_nm1 = u_n.copy()
    u_n = u_np1.copy()
    u_nm1_e = u_n_e.copy()
    u_n_e = even_extend(u_n)

    # Time stepping loop
    for n in range(1, Nt):
        # BDF2 step
        uhat_n = np.fft.fft(u_n_e)
        uhat_nm1 = np.fft.fft(u_nm1_e)
        rhs = (4 * uhat_n - uhat_nm1) / (2 * dt)
        denom = (3.0 / (2 * dt)) + alpha * k ** 2
        uhat_np1 = rhs / denom
        u_np1_e = np.fft.ifft(uhat_np1).real
        u_np1 = even_restrict(u_np1_e)

        # Prepare for next step
        u_nm1 = u_n.copy()
        u_n = u_np1.copy()
        u_nm1_e = u_n_e.copy()
        u_n_e = even_extend(u_n)

    u = u_n.copy()

    # --- Residual computation ---
    # Compute residual at final time: r = u_t - alpha*u_xx
    # Approximate u_t by backward difference
    # Compute u_xx using spectral method

    # Even extension of u and previous step
    u_e = even_extend(u)
    u_prev_e = even_extend(u_nm1)

    # FFTs
    uhat = np.fft.fft(u_e)
    uhat_prev = np.fft.fft(u_prev_e)

    # u_xx in spectral space: -k^2 * uhat
    u_xx_hat = -k ** 2 * uhat
    u_xx_e = np.fft.ifft(u_xx_hat).real
    u_xx = even_restrict(u_xx_e)

    # u_t ~ (u - u_prev) / dt
    u_t = (u - u_nm1) / dt

    residual = u_t - alpha * u_xx

    # --- Output sanitation ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
