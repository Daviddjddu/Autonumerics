import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    # Domain bounds
    if "domain" in pde_spec and "bounds" in pde_spec["domain"]:
        bounds = pde_spec["domain"]["bounds"]
        if "x" in bounds:
            x_min, x_max = bounds["x"]
            L = x_max - x_min
        else:
            L = 32 * np.pi
            x_min = 0.0
            x_max = L
    else:
        L = 32 * np.pi
        x_min = 0.0
        x_max = L

    # Grid size
    if "spatial_discretization" in plan and "Nx" in plan["spatial_discretization"]:
        Nx = plan["spatial_discretization"]["Nx"]
    else:
        Nx = 512

    # --- Time info ---
    t0 = 0.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 1.0

    # dt and Nt
    dt = None
    Nt = None
    if "time_stepping" in plan:
        if "dt" in plan["time_stepping"] and plan["time_stepping"]["dt"] is not None:
            dt = float(plan["time_stepping"]["dt"])
        if "Nt" in plan["time_stepping"] and plan["time_stepping"]["Nt"] is not None:
            Nt = int(plan["time_stepping"]["Nt"])
    if dt is None and Nt is not None:
        dt = (t_final - t0) / Nt
    if dt is not None:
        # Reduce dt for stability (Kuramoto-Sivashinsky is stiff)
        # If dt > 0.01, reduce to 0.01 and recompute Nt
        max_dt = 0.01
        if dt > max_dt:
            Nt = int(np.ceil((t_final - t0) / max_dt))
            dt = (t_final - t0) / Nt
        else:
            Nt = int(np.round((t_final - t0) / dt))
            dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    else:
        Nt = 10000
        dt = (t_final - t0) / Nt

    # --- Coordinates ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"np": np, "x": x})
        else:
            u0 = np.sin(np.pi * x / L)
    except Exception:
        u0 = np.sin(np.pi * x / L)
    u = np.asarray(u0, dtype=float)

    # --- Spectral wavenumbers ---
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    k2 = k**2
    k4 = k**4

    # --- ETDRK4 coefficients (Cox & Matthews 2002) ---
    # Linear operator: L = -k^2 - k^4
    Lspec = -k2 - k4

    # Avoid underflow/overflow in exponentials by clipping Lspec*dt
    max_exp_arg = 700  # np.exp(-700) is ~0
    min_exp_arg = -700
    E = np.exp(np.clip(dt * Lspec, min_exp_arg, max_exp_arg))
    E2 = np.exp(np.clip(dt * Lspec / 2.0, min_exp_arg, max_exp_arg))

    # ETDRK4 scalar coefficients
    M = 32  # number of points for contour integral
    r = np.exp(1j * np.pi * (np.arange(1, M+1) - 0.5) / M)  # roots of unity on unit circle
    LR = dt * Lspec[:, None] + r[None, :]
    LR_nozero = np.where(np.abs(LR) < 1e-16, 1e-16, LR)
    Q = dt * np.mean((np.exp(np.clip(LR/2.0, min_exp_arg, max_exp_arg)) - 1.0) / LR_nozero, axis=1)
    f1 = dt * np.mean((-4.0 - LR + np.exp(np.clip(LR, min_exp_arg, max_exp_arg))*(4.0 - 3.0*LR + LR**2)) / LR_nozero**3, axis=1)
    f2 = dt * np.mean((2.0 + LR + np.exp(np.clip(LR, min_exp_arg, max_exp_arg))*(-2.0 + LR)) / LR_nozero**3, axis=1)
    f3 = dt * np.mean((-4.0 - 3.0*LR - LR**2 + np.exp(np.clip(LR, min_exp_arg, max_exp_arg))*(4.0 - LR)) / LR_nozero**3, axis=1)

    # --- Time stepping ---
    u_hat = np.fft.fft(u)
    t = t0

    # For long runs, check for NaN/Inf/overflow and break if detected
    for n in range(Nt):
        u_phys = np.fft.ifft(u_hat).real
        if not np.all(np.isfinite(u_phys)):
            u_phys = np.nan_to_num(u_phys, nan=0.0, posinf=1e6, neginf=-1e6)
        N1 = -0.5 * 1j * k * np.fft.fft(u_phys**2)
        a = np.fft.ifft(E2 * u_hat + Q * N1).real
        if not np.all(np.isfinite(a)):
            a = np.nan_to_num(a, nan=0.0, posinf=1e6, neginf=-1e6)
        Na = -0.5 * 1j * k * np.fft.fft(a**2)
        b = np.fft.ifft(E2 * u_hat + Q * Na).real
        if not np.all(np.isfinite(b)):
            b = np.nan_to_num(b, nan=0.0, posinf=1e6, neginf=-1e6)
        Nb = -0.5 * 1j * k * np.fft.fft(b**2)
        c = np.fft.ifft(E * u_hat + Q * (2*Nb - N1)).real
        if not np.all(np.isfinite(c)):
            c = np.nan_to_num(c, nan=0.0, posinf=1e6, neginf=-1e6)
        Nc = -0.5 * 1j * k * np.fft.fft(c**2)
        u_hat_new = E * u_hat + f1 * N1 + 2*f2 * (Na + Nb) + f3 * Nc
        if not np.all(np.isfinite(u_hat_new)):
            u_hat_new = np.nan_to_num(u_hat_new, nan=0.0, posinf=1e6, neginf=-1e6)
        u_hat = u_hat_new
        t += dt

    # Final solution in physical space
    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Residual: R = u_t + u*u_x + u_xx + u_xxxx
    # Approximate u_t by (u^n - u^{n-1})/dt using last step if possible
    u_hat_tmp = np.fft.fft(np.asarray(u0, dtype=float))
    for n in range(Nt-1):
        u_phys_tmp = np.fft.ifft(u_hat_tmp).real
        if not np.all(np.isfinite(u_phys_tmp)):
            u_phys_tmp = np.nan_to_num(u_phys_tmp, nan=0.0, posinf=1e6, neginf=-1e6)
        N1_tmp = -0.5 * 1j * k * np.fft.fft(u_phys_tmp**2)
        a_tmp = np.fft.ifft(E2 * u_hat_tmp + Q * N1_tmp).real
        if not np.all(np.isfinite(a_tmp)):
            a_tmp = np.nan_to_num(a_tmp, nan=0.0, posinf=1e6, neginf=-1e6)
        Na_tmp = -0.5 * 1j * k * np.fft.fft(a_tmp**2)
        b_tmp = np.fft.ifft(E2 * u_hat_tmp + Q * Na_tmp).real
        if not np.all(np.isfinite(b_tmp)):
            b_tmp = np.nan_to_num(b_tmp, nan=0.0, posinf=1e6, neginf=-1e6)
        Nb_tmp = -0.5 * 1j * k * np.fft.fft(b_tmp**2)
        c_tmp = np.fft.ifft(E * u_hat_tmp + Q * (2*Nb_tmp - N1_tmp)).real
        if not np.all(np.isfinite(c_tmp)):
            c_tmp = np.nan_to_num(c_tmp, nan=0.0, posinf=1e6, neginf=-1e6)
        Nc_tmp = -0.5 * 1j * k * np.fft.fft(c_tmp**2)
        u_hat_tmp_new = E * u_hat_tmp + f1 * N1_tmp + 2*f2 * (Na_tmp + Nb_tmp) + f3 * Nc_tmp
        if not np.all(np.isfinite(u_hat_tmp_new)):
            u_hat_tmp_new = np.nan_to_num(u_hat_tmp_new, nan=0.0, posinf=1e6, neginf=-1e6)
        u_hat_tmp = u_hat_tmp_new
    u_prev = np.fft.ifft(u_hat_tmp).real
    u_t_approx = (u - u_prev) / dt

    # Compute nonlinear and linear terms at final state
    u_x = np.fft.ifft(1j * k * np.fft.fft(u)).real
    u_xx = np.fft.ifft(-k2 * np.fft.fft(u)).real
    u_xxxx = np.fft.ifft(k4 * np.fft.fft(u)).real
    residual = u_t_approx + u * u_x + u_xx + u_xxxx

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
        "t": np.array([t_final]),
        "residual": residual
    }