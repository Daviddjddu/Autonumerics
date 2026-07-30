import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid ---
    L = None
    if "domain" in pde_spec and "bounds" in pde_spec["domain"] and "x" in pde_spec["domain"]["bounds"]:
        x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    else:
        x_min, x_max = 0.0, 32 * np.pi
    L = x_max - x_min

    Nx = 384
    if "spatial_discretization" in plan and "Nx" in plan["spatial_discretization"]:
        if plan["spatial_discretization"]["Nx"] is not None:
            Nx = int(plan["spatial_discretization"]["Nx"])
    dx = L / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # --- Time parameters ---
    t0 = 0.0
    t1 = 100.0
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = 0.2
    if "time_stepping" in plan and "dt" in plan["time_stepping"]:
        dt = float(plan["time_stepping"]["dt"])
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x):
        try:
            return eval(ic_expr, {"np": np, "x": x})
        except Exception:
            return np.sin(np.pi * x / L)
    u0 = eval_ic(x)
    u0 = np.asarray(u0, dtype=float)
    if u0.shape != (Nx,):
        u0 = np.resize(u0, (Nx,))

    # --- Spectral wavenumbers ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # shape (Nx,)
    k2 = k**2
    k4 = k**4

    # --- Dealiasing mask (2/3 rule) ---
    dealias = np.zeros(Nx, dtype=bool)
    cutoff = int(Nx // 3)
    dealias[:cutoff] = True
    dealias[-cutoff:] = True

    # --- IMEX BDF2 coefficients ---
    # BDF2: (3u^{n+1} - 4u^n + u^{n-1})/(2dt) = L(u^{n+1}) + N^*
    # L(u) = -u_xx - u_xxxx (linear, implicit)
    # N(u) = -u u_x (nonlinear, explicit)
    # For n=0, use BDF1 (Backward Euler): (u^{1} - u^0)/dt = L(u^{1}) + N(u^0)
    # All in spectral space

    # --- Helper: nonlinear term in dealiasing spectral space ---
    def nonlinear_term(u_phys):
        # Compute -u u_x in physical space, then FFT and dealias
        u_hat = np.fft.fft(u_phys)
        u_x_phys = np.fft.ifft(1j * k * u_hat).real
        nonlinear_phys = -u_phys * u_x_phys
        nonlinear_hat = np.fft.fft(nonlinear_phys)
        # Dealias
        nonlinear_hat[~dealias] = 0.0
        return nonlinear_hat

    # --- Storage ---
    u_hat = np.fft.fft(u0)
    u_hat_prev = u_hat.copy()  # for BDF2
    # For first step, store u_phys_prev as well
    u_phys_prev = np.fft.ifft(u_hat_prev).real

    # --- Precompute linear operator in spectral space ---
    # L(u) = -k^2 u - k^4 u
    L_hat = -k2 + -k4
    # For BDF2: denominator for implicit solve
    # For BDF1: (1/dt - L_hat)
    # For BDF2: (3/(2dt) - L_hat)
    denom_bdf1 = (1.0/dt - L_hat)
    denom_bdf2 = (3.0/(2*dt) - L_hat)

    # --- Time stepping ---
    u_hat_hist = [u_hat.copy()] if Nt <= 1000 else None  # only store if tiny
    for n in range(Nt):
        t_n = t_array[n]
        if n == 0:
            # First step: Backward Euler (BDF1)
            N0_hat = nonlinear_term(np.fft.ifft(u_hat_prev).real)
            rhs = u_hat_prev/dt + N0_hat
            u_hat_new = rhs / denom_bdf1
        else:
            # BDF2
            u_phys = np.fft.ifft(u_hat).real
            N_hat = nonlinear_term(u_phys)
            N_hat_prev = nonlinear_term(u_phys_prev)
            rhs = (4.0*u_hat - u_hat_prev)/(2*dt) + 2*N_hat - N_hat_prev
            u_hat_new = rhs / denom_bdf2
            u_phys_prev = np.fft.ifft(u_hat).real
            u_hat_prev = u_hat.copy()
        u_hat = u_hat_new
        if u_hat_hist is not None:
            u_hat_hist.append(u_hat.copy())

    # --- Final solution in physical space ---
    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Residual: u_t + u u_x + u_xx + u_xxxx
    # Approximate u_t by backward difference if possible
    if Nt >= 1:
        # Use last two steps to approximate u_t
        if u_hat_hist is not None and len(u_hat_hist) >= 2:
            u_prev = np.fft.ifft(u_hat_hist[-2]).real
        else:
            # Recompute previous step using BDF2 backward
            # This is a fallback: step back one dt using explicit Euler
            u_prev = u - dt * (
                -u * np.fft.ifft(1j * k * np.fft.fft(u)).real
                + np.fft.ifft(-k2 * np.fft.fft(u)).real
                + np.fft.ifft(-k4 * np.fft.fft(u)).real
            )
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)

    # Compute nonlinear and linear terms at final state
    u_hat_final = np.fft.fft(u)
    u_x = np.fft.ifft(1j * k * u_hat_final).real
    nonlinear = u * u_x
    u_xx = np.fft.ifft(-k2 * u_hat_final).real
    u_xxxx = np.fft.ifft(-k4 * u_hat_final).real
    residual = u_t + nonlinear + u_xx + u_xxxx

    # --- Output ---
    u = np.asarray(u, dtype=float)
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
