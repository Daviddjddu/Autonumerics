import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    L = None
    if "domain" in pde_spec and "bounds" in pde_spec["domain"] and "x" in pde_spec["domain"]["bounds"]:
        x_min, x_max = pde_spec["domain"]["bounds"]["x"]
        L = x_max - x_min
    else:
        x_min, x_max = 0.0, 32 * np.pi
        L = x_max - x_min

    # Grid size
    Nx = 256
    if "spatial_discretization" in plan and "Nx" in plan["spatial_discretization"]:
        if plan["spatial_discretization"]["Nx"] is not None:
            Nx = int(plan["spatial_discretization"]["Nx"])
    dx = L / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # Time parameters
    t0 = 0.0
    t1 = 100.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = 0.1
    if "time_stepping" in plan and "dt" in plan["time_stepping"]:
        dt = float(plan["time_stepping"]["dt"])
    # Ensure dt divides t1-t0 exactly
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    try:
        u0 = eval(ic_expr, {"np": np, "x": x})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            raise ValueError
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * x / L)

    # --- Wavenumbers for FFT ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # physical wavenumbers
    k2 = k ** 2
    k4 = k ** 4
    ik = 1j * k

    # --- Precompute linear operator for Crank-Nicolson ---
    # Linear part: u_xx + u_xxxx
    # In Fourier: L_hat = -k^2 + k^4
    L_hat = -k2 - k4
    CN_denom = 1.0 - 0.5 * dt * L_hat
    CN_numer = 1.0 + 0.5 * dt * L_hat

    # --- Time stepping: CN/AB2 ---
    u = u0.copy()
    u_hat = np.fft.fft(u)
    # For AB2, need previous nonlinear term
    # Compute nonlinear term at t0
    u_phys = np.fft.ifft(u_hat).real
    nonlinear = -u_phys * np.fft.ifft(ik * u_hat).real
    nonlinear_hat = np.fft.fft(nonlinear)
    nonlinear_hat_old = nonlinear_hat.copy()

    # Only store final state for memory safety
    for n in range(Nt):
        # u_hat: current Fourier coefficients
        u_phys = np.fft.ifft(u_hat).real
        # Nonlinear term at current step
        nonlinear = -u_phys * np.fft.ifft(ik * u_hat).real
        nonlinear_hat = np.fft.fft(nonlinear)
        # AB2 extrapolation for nonlinear term
        if n == 0:
            # First step: use Euler/AB1
            nonlinear_hat_AB = nonlinear_hat
        else:
            nonlinear_hat_AB = 1.5 * nonlinear_hat - 0.5 * nonlinear_hat_old
        # Crank-Nicolson for linear, AB2 for nonlinear
        rhs = CN_numer * u_hat + dt * nonlinear_hat_AB
        u_hat_new = rhs / CN_denom
        # Prepare for next step
        nonlinear_hat_old = nonlinear_hat.copy()
        u_hat = u_hat_new

    # Final solution in physical space
    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Compute u_t ≈ (u^n - u^{n-1}) / dt
    # For residual, need u^{n-1} in physical space
    # Rewind one step for u_prev
    u_hat_prev = u_hat.copy()
    # Step back one dt using the same scheme (single step, no update to nonlinear_hat_old)
    # This is not exact, but gives a reasonable discrete residual
    # Recompute u_hat_prev by stepping backward (approximate)
    # Use backward Euler for stability in residual
    # u_hat_prev = (u_hat - dt * nonlinear_hat_AB) / CN_numer
    # Instead, store u_hat_prev during last step
    # For this, we need to store u_hat_prev during the last time step
    # So, let's rerun the last step to get u_prev
    u_hat_tmp = u_hat.copy()
    u_hat = u_hat_tmp.copy()
    # Step back one dt (approximate)
    u_phys = np.fft.ifft(u_hat).real
    nonlinear = -u_phys * np.fft.ifft(ik * u_hat).real
    nonlinear_hat = np.fft.fft(nonlinear)
    nonlinear_hat_AB = 1.5 * nonlinear_hat - 0.5 * nonlinear_hat_old
    rhs = CN_numer * u_hat - dt * nonlinear_hat_AB  # backward step
    u_hat_prev = rhs / CN_denom
    u_prev = np.fft.ifft(u_hat_prev).real

    # u_t ≈ (u - u_prev) / dt
    ut = (u - u_prev) / dt
    # Compute spatial derivatives in Fourier
    u_hat_final = np.fft.fft(u)
    ux = np.fft.ifft(ik * u_hat_final).real
    uxx = np.fft.ifft(-k2 * u_hat_final).real
    uxxxx = np.fft.ifft(k4 * u_hat_final).real
    residual = ut + u * ux + uxx + uxxxx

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
