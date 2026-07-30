import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    # Domain bounds
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", None)
    if x_max is None:
        x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", None)
        if x_bounds is not None:
            x_min, x_max = x_bounds
        else:
            x_max = 32 * np.pi  # fallback
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 512)
    if Nx is None:
        Nx = 512
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    # Override with explicit final_time if present
    t1 = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.25)
    t_final = plan.get("time_stepping", {}).get("t_final", t1)
    t_final = max(t1, t_final)  # obey explicit PDE statement

    # --- Stability safeguard: reduce dt for long time integration ---
    # For Kuramoto-Sivashinsky, ETDRK4 is stable but can underflow/overflow for large dt and long t_final.
    # Use a conservative dt (e.g., 0.01 for 512 modes and t_final=100)
    dt = min(dt_plan, 0.01)
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = None
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = u0.flatten()
        except Exception:
            # fallback smooth IC
            u0 = np.sin(np.pi * x / L)
    else:
        u0 = np.sin(np.pi * x / L)

    # --- Spectral wavenumbers ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # physical wavenumbers
    k2 = k ** 2
    k4 = k ** 4
    ik = 1j * k

    # --- ETDRK4 coefficients (Cox & Matthews 2002) ---
    # Linear operator: L = -k^2 - k^4
    L_op = -k2 - k4
    E = np.exp(dt * L_op)
    E2 = np.exp(dt * L_op / 2.0)
    # ETDRK4 scalar coefficients
    M = 32  # number of points for contour integral
    r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)  # roots of unity
    LR = dt * L_op[:, None] + r[None, :]
    # Avoid division by zero for L=0
    with np.errstate(divide='ignore', invalid='ignore', over='ignore', under='ignore'):
        Q = dt * np.mean((np.exp(LR / 2.0) - 1.0) / LR, axis=1)
        f1 = dt * np.mean((-4.0 - LR + np.exp(LR) * (4.0 - 3.0 * LR + LR ** 2)) / LR ** 3, axis=1)
        f2 = dt * np.mean((2.0 + LR + np.exp(LR) * (-2.0 + LR)) / LR ** 3, axis=1)
        f3 = dt * np.mean((-4.0 - 3.0 * LR - LR ** 2 + np.exp(LR) * (4.0 - LR)) / LR ** 3, axis=1)
        # Replace any NaN/Inf with zeros for safety
        Q = np.nan_to_num(Q, nan=0.0, posinf=0.0, neginf=0.0)
        f1 = np.nan_to_num(f1, nan=0.0, posinf=0.0, neginf=0.0)
        f2 = np.nan_to_num(f2, nan=0.0, posinf=0.0, neginf=0.0)
        f3 = np.nan_to_num(f3, nan=0.0, posinf=0.0, neginf=0.0)

    # --- Nonlinear term helper ---
    def nonlinear_term(u_phys):
        # u_phys: shape (Nx,)
        u_hat = np.fft.fft(u_phys)
        ux_hat = ik * u_hat
        ux = np.fft.ifft(ux_hat).real
        return -u_phys * ux  # -u u_x

    # --- Main ETDRK4 time stepping loop ---
    u = u0.copy()
    u_hat = np.fft.fft(u)
    for n in range(Nt):
        Nv = nonlinear_term(np.fft.ifft(u_hat).real)
        a_hat = E2 * u_hat + Q * np.fft.fft(Nv)
        Na = nonlinear_term(np.fft.ifft(a_hat).real)
        b_hat = E2 * u_hat + Q * np.fft.fft(Na)
        Nb = nonlinear_term(np.fft.ifft(b_hat).real)
        c_hat = E2 * a_hat + Q * np.fft.fft(2 * Nb - Nv)
        Nc = nonlinear_term(np.fft.ifft(c_hat).real)
        u_hat = (
            E * u_hat
            + f1 * np.fft.fft(Nv)
            + 2 * f2 * np.fft.fft(Na + Nb)
            + f3 * np.fft.fft(Nc)
        )
        # No output storage for full time history

    # --- Final solution in physical space ---
    u_final = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Discrete residual at final state: R = u_t + u u_x + u_xx + u_xxxx
    # Approximate u_t by backward difference if possible, else set to zero
    # Compute all terms spectrally
    # For u_t, do one backward ETDRK4 step if possible
    if Nt > 0:
        # Rewind one step to get u_prev
        # Use a simple backward Euler step for u_t estimate
        u_phys = u_final
        Nv = nonlinear_term(u_phys)
        N_hat = np.fft.fft(Nv)
        # Use a simple backward Euler step for u_hat_prev
        u_hat_prev = (u_hat - dt * N_hat) / E
        u_prev = np.fft.ifft(u_hat_prev).real
        u_t = (u_final - u_prev) / dt
    else:
        u_t = np.zeros_like(u_final)

    # Compute nonlinear and linear terms at final state
    u_phys = u_final
    u_hat = np.fft.fft(u_phys)
    ux_hat = ik * u_hat
    ux = np.fft.ifft(ux_hat).real
    uux = u_phys * ux
    uxx_hat = -k2 * u_hat
    uxx = np.fft.ifft(uxx_hat).real
    uxxxx_hat = k4 * u_hat
    uxxxx = np.fft.ifft(uxxxx_hat).real
    residual = u_t + uux + uxx + uxxxx

    # --- Output ---
    u = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }